"""Black-box checks for the nonnegative, zero-origin image2 input-seek contract."""

import hashlib
import json
import struct
import subprocess
import time
import zlib
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def invoke(argv, cwd):
    result = subprocess.run(argv, cwd=cwd, capture_output=True, timeout=30)
    if result.returncode:
        raise RuntimeError(f"{argv}: {result.stderr.decode(errors='replace')[-1200:]}")
    return result.stdout


def fixtures(folder):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    checksums, originals = [], []
    for i in range(9):
        raw = bytes((j * 73 + j // 7 + 31 * i) % 256 for j in range(17 * 13 * 4))
        scan = b"".join(b"\0" + raw[y * 68 : (y + 1) * 68] for y in range(13))
        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", 17, 13, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(scan))
            + chunk(b"IEND", b"")
        )
        name = f"shot%{57 + i:04}.png"
        (folder / name).write_bytes(png)
        checksums.append([name, digest(png)])
        originals.append(raw)
    return checksums, originals


def cases(full):
    yield "reported", 24000, 1001, 300000, 2
    for us in (0, 19999, 20000, 20001, 340000, 360000):
        yield "boundary", 25, 1, us, 3
    if full:
        # Distinct validation rates and offsets, fixed before implementing any
        # repairs arising from the validation run.
        for num, den in ((7, 3), (30, 1), (30000, 1001), (60000, 1001)):
            for i in (0, 3, 8, 9):
                half = (2 * i + 1) * den * 1_000_000 // (2 * num)
                for delta in (-1, 0, 1):
                    yield "validation", num, den, half + delta, 4


def compare(pin, ff, fp, oracle_hash, directory, cache, full, mutant=None):
    subprocess_seconds = {
        "oracle": 0.0,
        "readback_probe": 0.0,
        "wedeo": 0.0,
        "mutant": 0.0,
    }

    def run(argv, cwd):
        engine = {
            str(ff): "oracle",
            str(fp): "readback_probe",
            str(pin): "wedeo",
            str(mutant): "mutant",
        }[argv[0]]
        started = time.monotonic()
        try:
            return invoke(argv, cwd)
        finally:
            subprocess_seconds[engine] += time.monotonic() - started

    checksums, originals = fixtures(directory)
    rows, clocks = [], []
    for group, num, den, us, cap in cases(full):
        options = [
            "-framerate",
            f"{num}/{den}",
            "-start_number",
            "57",
            "-ss",
            f"{us}us",
            "-i",
            "shot%%%04d.png",
            "-frames:v",
            str(cap),
            "-fps_mode",
            "passthrough",
        ]
        raw = [*options, "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1"]
        stock = [str(ff), "-v", "error", "-threads", "1", *raw]
        key = digest(
            json.dumps(
                [oracle_hash, stock[1:], checksums], separators=(",", ":")
            ).encode()
        )
        entry = cache / (key + ".rgba")
        cached = not full and entry.exists()
        reference = entry.read_bytes() if cached else run(stock, directory)
        # Independent identity check also detects a corrupt or stale cache entry.
        start = (2 * us * num + den * 1_000_000) // (2 * den * 1_000_000)
        wanted = b"".join(originals[start : start + cap])
        if wanted != reference:
            raise AssertionError(
                f"reference/model mismatch: {num}/{den} {us}us ({key})"
            )
        if not cached:
            pending = entry.with_suffix(".tmp")
            pending.write_bytes(reference)
            pending.replace(entry)
        got = run([str(pin), "ffmpeg", "-v", "error", *raw], directory)
        if got != reference:
            frame_bytes = len(originals[0])
            index = next(
                (i for i, (a, b) in enumerate(zip(got, reference)) if a != b),
                min(len(got), len(reference)),
            )
            f = index // frame_bytes

            def identify(data):
                picture = data[f * frame_bytes : (f + 1) * frame_bytes]
                if not picture:
                    return "EOF"
                return (
                    originals.index(picture)
                    if picture in originals
                    else digest(picture)
                )

            raise AssertionError(
                f"{num}/{den} seek={us}us first mismatch at output frame {f}, byte {index}: "
                f"expected source {identify(reference)}, got {identify(got)}; input and oracle key {key}"
            )
        row = dict(
            group=group,
            rate=[num, den],
            seek_us=us,
            limit=cap,
            indices=list(range(start, min(start + cap, len(originals)))),
            sha256=digest(got),
            reference_cache_hit=cached,
            argv=raw,
        )
        if mutant and group == "reported":
            bad = run([str(mutant), "ffmpeg", "-v", "error", *raw], directory)
            if bad != originals[8] or bad == got:
                raise AssertionError("expected deliberate omission of picture 7")
            row["mutant_indices"] = [8]
            row["mutant_sha256"] = digest(bad)
        rows.append(row)
        if group == "reported" or (full and group == "boundary" and us == 20000):
            histories = []
            for engine in ([str(ff), "-threads", "1"], [str(pin), "ffmpeg"]):
                movie = directory / "clock.mkv"
                run(
                    [
                        *engine,
                        "-v",
                        "error",
                        "-y",
                        *options,
                        "-c:v",
                        "ffv1",
                        str(movie),
                    ],
                    directory,
                )
                info = run(
                    [
                        str(fp),
                        "-v",
                        "error",
                        "-show_entries",
                        "stream=time_base:packet=pts,dts,duration",
                        "-of",
                        "json",
                        str(movie),
                    ],
                    directory,
                )
                history = json.loads(info)
                if (
                    len(history["packets"]) != len(row["indices"])
                    or history["packets"][0]["pts"] != 0
                ):
                    raise AssertionError("archive start or count")
                decoded = run(
                    [
                        str(ff),
                        "-v",
                        "error",
                        "-threads",
                        "1",
                        "-i",
                        str(movie),
                        "-fps_mode",
                        "passthrough",
                        "-pix_fmt",
                        "rgba",
                        "-f",
                        "rawvideo",
                        "pipe:1",
                    ],
                    directory,
                )
                if decoded != wanted:
                    raise AssertionError("archive pixels")
                histories.append(history)
            if histories[0] != histories[1]:
                raise AssertionError(f"archive clocks differ: {histories}")
            clocks.append(
                dict(
                    rate=[num, den],
                    seek_us=us,
                    history=histories[0],
                    pixels=digest(wanted),
                )
            )
    return dict(
        inputs=checksums,
        cases=rows,
        archives=clocks,
        subprocess_seconds={k: round(v, 4) for k, v in subprocess_seconds.items()},
    )
