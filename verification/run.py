#!/usr/bin/env python3
"""Build Wedeo, check shared Rust with Verus, and replay the pinned FFmpeg oracle."""

from contextlib import contextmanager
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LAB = ROOT.parent
LOCK = json.loads((HERE / "toolchain.json").read_text())


@contextmanager
def timed(receipt, name):
    start = time.monotonic()
    try:
        yield
    finally:
        timings = receipt.setdefault("stage_seconds", {})
        timings[name] = round(time.monotonic() - start, 4)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    actual = sha(path)
    if actual != expected:
        raise RuntimeError(f"pin mismatch: {path}: {actual}")
    return actual


def execute(cmd, cwd, env, timeout):
    p = subprocess.run(
        cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout
    )
    if p.returncode:
        raise RuntimeError(
            f"{cmd[0]} exited {p.returncode}:\n{(p.stdout + p.stderr)[-2800:]}"
        )
    return p.stdout + p.stderr


def prove(verifier, tool, rust, source, env, directory, negative=False):
    args = [
        verifier,
        "--sysroot",
        rust,
        "--extern",
        f"vstd={tool / 'libvstd.rlib'}",
        "-L",
        f"dependency={tool}",
        "--crate-type",
        "lib",
        "--no-cheating",
        source,
    ]
    proc = subprocess.run(
        args, cwd=directory, env=env, capture_output=True, text=True, timeout=90
    )
    output = proc.stdout + proc.stderr
    if negative:
        if proc.returncode == 0 or "postcondition not satisfied" not in output:
            raise RuntimeError(f"expected mutant contract violation:\n{output[-1800:]}")
    elif proc.returncode or not re.search(
        r"verification results:: [1-9]\d* verified, 0 errors", output
    ):
        raise RuntimeError(output[-2100:])
    return output.strip()


def verify(options, receipt, state):
    suite = HERE / options.component
    component = json.loads((suite / "component.json").read_text())
    kernel = Path(component["kernel"])
    receipt.update(
        component=options.component,
        contract=component["contract"],
        c_to_spec=component["c_to_spec"],
        trusted_boundary=component["trusted_boundary"],
    )
    tools = options.verus.resolve()
    rust = options.rust.resolve()
    for name, h in LOCK["verus_files"].items():
        checked(tools / name, h)
    env = os.environ.copy()
    env.update(
        PATH=f"{rust / 'bin'}:{env['PATH']}",
        LD_LIBRARY_PATH=str(rust / "lib"),
        VERUS_ROOT=str(tools),
        VERUS_Z3_PATH=str(tools / "z3"),
        LC_ALL="C",
        CARGO_BUILD_JOBS="2",
        CARGO_TARGET_DIR=str(options.target.resolve()),
        CARGO_PROFILE_DEV_DEBUG="0",
    )
    env["TMPDIR"] = str(state / "tmp")
    version = execute([rust / "bin/rustc", "-Vv"], ROOT, env, 20)
    if "release: 1.100.0\n" not in version:
        raise RuntimeError(version)
    receipt.update(
        toolchain=LOCK,
        rustc=version,
        source_commit=execute(["git", "rev-parse", "HEAD"], ROOT, env, 20).strip(),
        worktree_status=execute(["git", "status", "--short"], ROOT, env, 30).strip(),
        kernel_sha256=sha(ROOT / kernel),
        proof_sha256=sha(suite / "proof.rs"),
    )
    for p in [ROOT / kernel, suite / "proof.rs"]:
        if re.search(
            r"\b(?:assume|admit|assume_specification|external_body|trusted)\b",
            p.read_text(),
        ):
            raise RuntimeError(f"review trusted escape in {p}")
    full = options.mode == "release"
    with tempfile.TemporaryDirectory(dir=state / "tmp") as td:
        tmp = Path(td)
        with timed(receipt, "verus"):
            receipt["verus"] = prove(
                tools / "rust_verify", tools, rust, suite / "proof.rs", env, tmp
            )
        if options.mode == "proof":
            return
        ff = options.ffmpeg.resolve()
        fp = ff.with_name("ffprobe")
        checked(ff, LOCK["ffmpeg"])
        checked(fp, LOCK["ffprobe"])
        spec = importlib.util.spec_from_file_location(
            "wedeo_component_cases", suite / "cases.py"
        )
        cases = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cases)
        cargo = [
            rust / "bin/cargo",
            "build",
            "--locked",
            "--offline",
            "--release",
            "-p",
            "wedeo-cli",
            "--bin",
            "wedeo",
        ]
        pin = options.target.resolve() / "release/wedeo"
        with options.build_lock.open("a") as lock:
            with timed(receipt, "build_lock_wait"):
                fcntl.flock(lock, fcntl.LOCK_EX)
            with timed(receipt, "cargo_build"):
                execute(cargo, ROOT, env, 1200)
            # A private snapshot keeps a concurrent Cargo relink from changing the tested bytes.
            snapshot = tmp / "wedeo"
            shutil.copyfile(pin, snapshot)
            snapshot.chmod(0o555)
            mutant = None
            if full:
                wrapper = tmp / "rustc-wrapper"
                wrapper.write_text(
                    "#!/bin/sh\nexec python3 "
                    + shlex.quote(str(HERE / "mutant.py"))
                    + ' "$@"\n'
                )
                wrapper.chmod(0o755)
                me = {
                    **env,
                    "WEDEO_MUTATION_DIR": str(tmp),
                    "WEDEO_MUTATION_SPEC": str(suite / "component.json"),
                    "RUSTC_WRAPPER": str(wrapper),
                }
                # stdout/stderr and final binary for the ordinary build are isolated
                # from the second rustc invocation in the negative-control wrapper.
                cmd = [*cargo]
                cmd[1] = "rustc"
                cmd += [
                    "--",
                    "--cfg=wedeo_seek_mutation_check",
                    "--cfg",
                    f'wedeo_seek_run="{tmp.name}"',
                ]
                with timed(receipt, "mutant_build"):
                    execute(cmd, ROOT, me, 1200)
                mutant = tmp / "mutant-wedeo"
                receipt["mutant_cli_sha256"] = sha(mutant)
        if full:
            shadow = tmp / "proof-mutant"
            m = shadow / kernel
            m.parent.mkdir(parents=True)
            shutil.copyfile(tmp / "src" / kernel.relative_to("bins/wedeo-cli/src"), m)
            test = shadow / suite.relative_to(ROOT) / "proof.rs"
            test.parent.mkdir(parents=True)
            shutil.copyfile(suite / "proof.rs", test)
            with timed(receipt, "mutant_verus"):
                receipt["mutant_verus"] = prove(
                    tools / "rust_verify", tools, rust, test, env, tmp, True
                )
        receipt["binary_sha256"] = sha(snapshot)
        with timed(receipt, "cli_comparison"):
            receipt.update(
                cases.compare(
                    snapshot, ff, fp, LOCK["ffmpeg"], tmp, state / "cache", full, mutant
                )
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=("proof", "fast", "release"), nargs="?", default="fast"
    )
    p.add_argument(
        "--component",
        choices=sorted(x.parent.name for x in HERE.glob("*/component.json")),
        default="numbered-seek",
    )
    p.add_argument(
        "--verus",
        type=Path,
        default=LAB / "verification-tools/verus-0.2026.11.29/verus-x86-linux",
    )
    p.add_argument(
        "--rust", type=Path, default=Path("/home/lain/.local/lib/rust-1.100.0")
    )
    p.add_argument("--ffmpeg", type=Path, default=LAB / "numbered-oracle/ffmpeg")
    p.add_argument("--target", type=Path, default=LAB / "target")
    p.add_argument("--state", type=Path, default=None)
    p.add_argument(
        "--build-lock", type=Path, default=Path("/tmp/ty-stale-triage-cargo.lock")
    )
    a = p.parse_args()
    state = (
        a.state
        or (
            LAB
            / "evidence"
            / (
                "verus-seek"
                if a.component == "numbered-seek"
                else f"verus-{a.component}"
            )
        )
    ).resolve()
    (state / "tmp").mkdir(parents=True, exist_ok=True)
    (state / "cache").mkdir(exist_ok=True)
    with (state / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dest = state / (a.mode + ".json")
        record = {
            "mode": a.mode,
            "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "status": "running",
        }

        def save():
            temp = dest.with_suffix(".pending")
            temp.write_text(json.dumps(record, indent=2) + "\n")
            temp.replace(dest)

        save()
        start = time.monotonic()
        try:
            verify(a, record, state)
            record["status"] = "passed"
        except Exception as e:
            record.update(status="failed", error=str(e))
            raise
        finally:
            record["seconds"] = round(time.monotonic() - start, 3)
            save()
        print(record["verus"])
        print(json.dumps(record["stage_seconds"], sort_keys=True))
        if a.mode != "proof":
            print(
                f"{len(record['cases'])} CLI cases, {len(record['archives'])} archive clocks"
            )
        print(dest)


if __name__ == "__main__":
    main()
