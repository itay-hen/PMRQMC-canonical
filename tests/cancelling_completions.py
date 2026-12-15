"""Run with python3 tests/cancelling_completions.py. Uses a temporary build."""
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
compiler = os.environ.get("CXX", "c++")
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    for name in ("prepare.cpp", "PMRQMC.cpp", "mainQMC.hpp", "divdiff.hpp", "parameters.hpp"):
        shutil.copy(root / name, work)
    # The two paths between aligned endpoints have opposite real weights.
    (work / "H.txt").write_text("1 1 X\n1 1 Z 2 X\n0.4 1 Z\n0.4 2 Z\n")
    (work / "O.txt").write_text("1 1 X 2 X\n")
    cc = [compiler, "-O3", "-std=c++17"]
    subprocess.run(cc + ["prepare.cpp", "-o", "prepare"], cwd=work, check=True)
    subprocess.run(["./prepare", "H.txt", "O.txt"], cwd=work, check=True)
    subprocess.run(cc + ["-DEXACTLY_REPRODUCIBLE", "-Dsteps=1000000", "-DTsteps=50000",
                         "PMRQMC.cpp", "-o", "qmc"], cwd=work, check=True)
    out = subprocess.check_output(["./qmc"], cwd=work, text=True)

lines = out.split("Observable #1: O.txt")[1].splitlines()
mean, error = (float(line.split()[-1]) for line in lines[1:3])
# Dense trace of XX exp(-H) divided by trace exp(-H), beta = 1.
exact = -0.06756544497922184
print("XX", mean, error, "exact", exact)
assert math.isfinite(mean) and 0 < error < 0.03 and abs(mean - exact) < 5 * error
