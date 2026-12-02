"""rustc wrapper for the optional release negative control. Always compile the real crate first."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

compiler, *args = sys.argv[1:]
result = subprocess.run([compiler, *args])
if result.returncode or "--cfg=wedeo_seek_mutation_check" not in args:
    sys.exit(result.returncode)
root = Path(os.environ["WEDEO_MUTATION_DIR"])
src = next(Path(a) for a in args if a.endswith("src/main.rs"))
mutated = root / "src"
shutil.copytree(src.parent, mutated)
spec = json.loads(Path(os.environ["WEDEO_MUTATION_SPEC"]).read_text())
clock = mutated / Path(spec["kernel"]).relative_to("bins/wedeo-cli/src")
before = clock.read_text()
token = spec["mutation"]["from"]
if before.count(token) != 1 or token == spec["mutation"]["to"]:
    raise RuntimeError("unexpected kernel; review mutation")
clock.write_text(before.replace(token, spec["mutation"]["to"]))
out = []
i = 0
while i < len(args):
    arg = args[i]
    if arg == "--out-dir":
        i += 2
        continue
    if arg.startswith("--emit="):
        arg = "--emit=link"
    if arg == str(src):
        arg = str(mutated / "main.rs")
    out.append(arg)
    i += 1
if str(mutated / "main.rs") not in out:
    raise RuntimeError("missing mutant source argument")
sys.exit(subprocess.run([compiler, *out, "-o", str(root / "mutant-wedeo")]).returncode)
