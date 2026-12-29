"""Differential tests against a Git revision. Run from any directory with Python 3."""
import argparse
import filecmp
import math
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASE = "457b7062e02704fdbb0e3d65f0cc529404d04e27"
CASES = {
    "triangle": ("examples/H_ZZ+XX_triangle.txt", []),
    "worm": ("examples/H_heis4_rotated.txt", ["WORM_UPDATE"]),
    "ring": ("examples_canonical/ring4", []),
    "defect": ("examples_canonical/tfim8_stage", ["DEFECT"]),
    "complex": ("", ["ABS_WEIGHTS"]),
    "no_diag": ("", []),
    "bilayer": ("bilayer", ["SIDE=6"]),
}

# Instrument temporary sources only. Record floating-point fields separately
# to avoid structure padding. Never draw extra random numbers.
TRACE = r"""
std::ofstream trace("walks.bin", std::ios::binary);
unsigned long long walks = 0, ratios = 0, updates = 0;
template<typename T> void record(const T &value) {
    trace.write(reinterpret_cast<const char *>(&value), sizeof(value));
}
void record_config() {
    record(q);
    trace << lattice.to_string();
    trace.write(reinterpret_cast<const char *>(Sq), q*sizeof(int));
}
void GetEnergies() {
    baseline_walk();
    ++walks;
    record('W'); record_config(); record(distance_from_identity);
    record(currD); record(currEnergy);
    for(int i=0; i<=q; ++i) {
        record(Energies[i]); record(currD_partial[i]);
    }
}
"""
RATIOS = r"""
    ++ratios;
    record('M'); record(newWeight.mantissa); record(newWeight.exponent);
    record(currWeight.mantissa); record(currWeight.exponent);
"""
UPDATES = r"""
void update() {
    baseline_update();
    ++updates;
    record('U'); record_config();
    record(currWeight.mantissa); record(currWeight.exponent);
}
"""


def instrument(source):
    def replace(a, b, count=1):
        nonlocal source
        if source.count(a) != count:
            raise ValueError("unexpected source structure at " + a)
        source = source.replace(a, b)
    replace("void GetEnergies(){", "void baseline_walk(){")
    marker = "ExExFloat GetWeight(){"
    replace(marker, TRACE + marker)
    marker = "double Metropolis(ExExFloat newWeight){"
    replace(marker, marker + RATIOS)
    replace("void update(){", "void baseline_update(){", 2)
    marker = "#ifdef MEASURE_CUSTOM_OBSERVABLES\n\nstd::complex<double> calc_MD0(int n){"
    replace(marker, UPDATES + marker)
    return source


def run(args, wd, stdout=sp.DEVNULL):
    sp.run(args, cwd=wd, check=True, stdout=stdout)


def inflation(values):
    """Independent reference for the paired, monotone autocovariance correction."""
    n = len(values)
    if n < 16:
        return 1.0
    mean = values[0] + math.fsum(v - values[0] for v in values) / n
    y = [v - mean for v in values]
    cov = [math.fsum(a * b for a, b in zip(y, y[k:])) for k in range(n // 4 + 1)]
    if cov[0] <= 0 or cov[1] <= 1.96 * cov[0] / math.sqrt(n):
        return 1.0
    pairs = []
    for a, b in zip(cov[::2], cov[1::2]):
        if a + b <= 0:
            break
        pairs.append(min(a + b, pairs[-1]) if pairs else a + b)
    return math.sqrt(2 * sum(pairs) / cov[0] - 1)


def expected_errors(stock):
    rows = (stock / "bins_281.txt").read_text().splitlines()[1:]
    sign, _, _, *obs = zip(*(map(float, row.split()) for row in rows))
    n = len(sign)
    avg = math.fsum(sign) / n

    def sem(x):
        return math.sqrt(math.fsum(v*v for v in x) / (n * (n - 1))) * inflation(x)

    yield sem([s - avg for s in sign])
    for col in obs:
        ratio = math.fsum(col) / math.fsum(sign)
        yield sem([(v - ratio*s) / avg for v, s in zip(col, sign)])

    # The stock run records the full and leave-one-out derived estimators.
    derived = {}
    for row in (stock / "derived.txt").read_text().splitlines():
        key, full, value = row.split()
        derived.setdefault(key, (float(full), []))[1].append(float(value))
    for full, values in derived.values():
        if len(values) != n:
            raise RuntimeError("missing jackknife samples")
        ss = math.fsum((v - full)**2 for v in values)
        yield math.sqrt(ss * (n - 1) / n) * inflation(values)


def check_output(stock, expected, actual):
    # Only the error values changed convention. Compare all other output exactly.
    def split(log):
        lines, errors = [], []
        for line in log.splitlines(keepends=True):
            if line.startswith(("std.dev.(sgn(W)) = ", "std.dev.(O) = ")):
                label, value = line.split(" = ")
                errors.append(float(value))
                line = label + "\n"
            lines.append(line)
        return lines, errors

    old, _ = split(expected)
    new, got = split(actual)
    if old != new:
        raise RuntimeError("stdout differs outside uncertainty estimates")
    ref = list(expected_errors(stock))
    if len(got) != len(ref):
        raise RuntimeError("wrong number of uncertainty estimates")
    for i, (a, b) in enumerate(zip(got, ref)):
        # stdout has nine significant digits.
        if not (math.isfinite(a) and a >= 0 and math.isclose(a, b, rel_tol=6e-9, abs_tol=1e-13)):
            raise RuntimeError(("std.dev.", i, a, b))


def compare(case, tmp, args):
    model, options = CASES[case]
    wd = tmp / case
    wd.mkdir()
    if model == "bilayer":
        shutil.copy(ROOT / "tests/bilayer.hpp", wd / "hamiltonian.hpp")
        (wd / "Jd.txt").write_text("-8.359\n")
    else:
        files = ["H.txt"]
        if case == "complex":
            (wd / "H.txt").write_text("0.13 1 Z\n-0.72 1 Z 2 Z\n-1 1 X\n0.3 1 Y\n-1 2 Y\n-0.4 1 X 2 X\n")
        elif case == "no_diag":
            (wd / "H.txt").write_text("-1 1 X\n-1 2 X\n-0.25 1 X 2 X\n")
        elif (ROOT / model).is_dir():
            for f in (ROOT / model).glob("*.txt"):
                shutil.copy(f, wd)
            files += sorted(p.name for p in wd.glob("O_*.txt"))
        else:
            shutil.copy(ROOT / model, wd / "H.txt")
        run([tmp / "prepare", *files], wd)
    for variant in ["stock", "both"] + (["diagonal"] if args.ablate else []):
        dest = wd / variant
        dest.mkdir()
        for f in wd.glob("*.txt"):
            shutil.copy(f, dest)
        shutil.copy(wd / "hamiltonian.hpp", dest)
        for name in ["mainQMC.hpp", "PMRQMC.cpp", "divdiff.hpp", "parameters.hpp"]:
            src = (sp.check_output(["git", "show", args.base + ":" + name], cwd=ROOT, text=True)
                   if variant == "stock" else (ROOT / name).read_text())
            if name == "divdiff.hpp":
                # Test-only access to both parts without converting to double.
                src = src.replace("class ExExFloat{\nprivate:", "class ExExFloat{\npublic:")
            if name == "mainQMC.hpp":
                src = instrument(src)
            if name == "PMRQMC.cpp":
                if variant == "stock":
                    marker = "jackknife_O[o] = compute_derived_observable(o);"
                    src = src.replace("double mean_derived_O[", 'std::ofstream derived("derived.txt"); double mean_derived_O[')
                    src = src.replace(marker, marker + """
                        derived << std::setprecision(17) << o << " " << mean_derived_O[o]
                                << " " << jackknife_O[o] << std::endl;""")
                src = src.replace("divdiff_clear_up();", '''trace << rng;
    std::cout << "counts " << walks << " " << ratios << " " << updates << std::endl;
    divdiff_clear_up();''')
            if name == "parameters.hpp" and case == "defect":
                src = src.replace("#define beta   1.0", "#define beta   4.0")
            (dest / name).write_text(src)
        flags = ["-D" + opt for opt in options]
        if variant == "diagonal":
            flags.extend(["-DPMR_FULL_REPLAY", "-DPMR_REFERENCE_DD"])
        run([args.cxx, "-O3", "-std=c++17", "-DEXACTLY_REPRODUCIBLE",
             "-DTsteps=1000", "-Dsteps=10000", "-DstepsPerMeasurement=4",
             *flags, "PMRQMC.cpp", "-o", "qmc"], dest)
        with (dest / "log").open("w") as out:
            run(["./qmc", "281"], dest, out)
        log = (dest / "log").read_text().split("wall-clock cpu time")[0]
        if "counts " not in log or "qmax =" in log:
            raise RuntimeError(log[-1000:])
        if variant == "stock":
            expected = log
            continue
        files = ["walks.bin", "bins_281.txt", "final_config_281.txt"]
        if case == "defect":
            files.append("stage_bins.txt")
        for name in files:
            if not filecmp.cmp(wd / "stock" / name, dest / name, shallow=False):
                raise RuntimeError((case, variant, name))
        check_output(wd / "stock", expected, log)
        print(case, variant, "PASS", log.split("counts ")[1].strip(), flush=True)
        (dest / "walks.bin").unlink()
    (wd / "stock/walks.bin").unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        run([args.cxx, "-std=c++17", "-O2", ROOT / "prepare.cpp", "-o", "prepare"], tmp)
        print("case variant status walks metropolis updates", flush=True)
        for case in args.cases:
            compare(case, tmp, args)
