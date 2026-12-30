#!/usr/bin/env python3
"""Compare the timed block heat bath (-DTIMED_BLOCK) with exact diagonalization.

Run from the repository root:  python3 tests/check_timed_block.py [seeds]
Each case is built in a temporary directory with EXACTLY_REPRODUCIBLE seeds 1000..1000+seeds-1.
A case passes if every observable is within 4.5 standard errors (scatter over seeds) of the exact value.
"""
import os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CXX = os.environ.get('CXX', 'g++')
PAULI = {'X': np.array([[0, 1], [1, 0]], complex), 'Y': np.array([[0, -1j], [1j, 0]]),
         'Z': np.array([[1, 0], [0, -1]], complex), 'I': np.eye(2, dtype=complex)}

def exact(path, beta):
    terms = []
    for line in open(path):
        t = line.split()
        if not t: continue
        terms.append((complex(t[0].replace('i', 'j')), [(int(t[k]), t[k + 1]) for k in range(1, len(t), 2)]))
    n = max(i for _, ops in terms for i, _ in ops)
    def op(ops):
        m = np.array([[1]], complex); d = dict(ops)
        for i in range(n, 0, -1): m = np.kron(m, PAULI[d.get(i, 'I')])   # spin 1 is the lowest bit
        return m
    H = sum(c * op(ops) for c, ops in terms)
    Hd = sum((c * op(ops) for c, ops in terms if all(p == 'Z' for _, p in ops)), np.zeros_like(H))
    e, v = np.linalg.eigh(H); w = np.exp(-beta * (e - e.min())); rho = (v * w) @ v.conj().T / w.sum()
    ev = lambda A: np.trace(rho @ A).real
    Ho = H - Hd
    return {'H': ev(H), 'H^2': ev(H @ H), 'H_{diag}': ev(Hd), 'H_{diag}^2': ev(Hd @ Hd),
            'H_{offdiag}': ev(Ho), 'H_{offdiag}^2': ev(Ho @ Ho)}

def run(name, hfile, beta, flags, seeds):
    d = tempfile.mkdtemp()
    try:
        for f in os.listdir(ROOT):
            if f.endswith(('.cpp', '.hpp')): shutil.copy(os.path.join(ROOT, f), d)
        p = open(os.path.join(d, 'parameters.hpp')).read()
        p = re.sub(r'#define beta .*', '#define beta   %r' % beta, p)
        open(os.path.join(d, 'parameters.hpp'), 'w').write(p)
        subprocess.run([CXX, '-O3', '-std=c++11', '-w', '-o', 'prepare.bin', 'prepare.cpp'], cwd=d, check=True)
        subprocess.run(['./prepare.bin', hfile], cwd=d, check=True, stdout=subprocess.DEVNULL)
        subprocess.run([CXX, '-O3', '-std=c++17', '-w', '-DEXACTLY_REPRODUCIBLE'] + flags.split() + ['-o', 'q.bin', 'PMRQMC.cpp'], cwd=d, check=True)
        def one(s):
            w = os.path.join(d, 'r%d' % s); os.mkdir(w)
            return subprocess.run([os.path.join(d, 'q.bin'), str(s)], cwd=w, check=True, capture_output=True, text=True).stdout
        with ThreadPoolExecutor(min(seeds, os.cpu_count() or 1)) as ex: outs = list(ex.map(one, range(seeds)))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    ref = exact(hfile, beta); vals = {k: [] for k in ref}; sgn = []; info = ''
    for o in outs:
        sgn.append(float(re.search(r'mean\(sgn\(W\)\) = (\S+)', o).group(1)))
        for m in re.finditer(r'Observable #\d+: (\S+)\nmean\(O\) = (\S+)', o):
            if m.group(1) in vals: vals[m.group(1)].append(float(m.group(2)))
        m = re.search(r'(?:Flip cluster|Timed block) update: (.*)', o)
        if m: info = m.group(1)
        if 'Warning: qmax' in o: info += ' QMAX-WARNING'
    worst = 0; rows = []
    for k in ref:
        a = np.array(vals[k]); se = a.std(ddof=1) / np.sqrt(len(a)); zs = (a.mean() - ref[k]) / se
        worst = max(worst, abs(zs)); rows.append('    %-14s %12.6f +- %.6f   exact %12.6f   z %+.2f' % (k, a.mean(), se, ref[k], zs))
    ok = worst < 4.5
    print('%s  %-34s beta %-4g sign %.3f  max|z| %.2f\n    [%s]' % ('PASS' if ok else 'FAIL', name, beta, np.mean(sgn), worst, info))
    if not ok or os.environ.get('VERBOSE'): print('\n'.join(rows))
    sys.stdout.flush()
    return ok

if __name__ == '__main__':
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ex = os.path.join(ROOT, 'examples'); tb = os.path.join(ROOT, 'tests', 'timed_block')
    mix = '-DTIMED_BLOCK -DTsteps=100000 -Dsteps=2000000'
    only = '-DTIMED_BLOCK -DTIMED_BLOCK_ONLY -DTsteps=2000 -Dsteps=100000 -DstepsPerMeasurement=1'
    cases = [
        ('tfim4 ordinary (reference)', ex + '/H_tfim4.txt', 1.0, '-DTsteps=100000 -Dsteps=2000000'),
        ('tfim4 timed', ex + '/H_tfim4.txt', 1.0, mix),
        ('tfim4 timed only', ex + '/H_tfim4.txt', 1.0, only),
        ('tfim4 timed only', ex + '/H_tfim4.txt', 3.0, only),
        ('tfim4 timed only, cap 2, slack 0.2', ex + '/H_tfim4.txt', 3.0, only + ' -DTIMED_BLOCK_CAP=2 -DTIMED_BLOCK_SLACK=0.2'),
        ('tfim4 timed with worm update', ex + '/H_tfim4.txt', 1.0, mix + ' -DWORM_UPDATE'),
        ('triangular ZZ+XX L=3 timed', ex + '/H_triangular_ZZ+XX_L=3.txt', 1.0, mix),
        ('triangular ZZ+XX L=3 timed only', ex + '/H_triangular_ZZ+XX_L=3.txt', 1.0, only),
        ('triangular ZZ+XX L=3 timed, cap 2', ex + '/H_triangular_ZZ+XX_L=3.txt', 1.0, mix + ' -DTIMED_BLOCK_CAP=2'),
        ('heis4 rotated timed', ex + '/H_heis4_rotated.txt', 1.0, mix),
        # no 'timed only' case here: the four two-spin operators form a ring whose cycle block moves cannot create
        ('neg triangle 1 timed (signed)', ex + '/H_neg_triangle_1.txt', 1.0, mix),
        ('mixed3 ordinary (reference)', tb + '/H_mixed3.txt', 1.5, '-DTsteps=100000 -Dsteps=2000000'),
        ('mixed3 timed (complex, signed)', tb + '/H_mixed3.txt', 1.5, mix),
        ('mixed3 timed only', tb + '/H_mixed3.txt', 1.5, only),
        ('mixed3 timed only, cap 8', tb + '/H_mixed3.txt', 1.5, only + ' -DTIMED_BLOCK_CAP=8'),
        ('mixed3 timed, ABS_WEIGHTS', tb + '/H_mixed3.txt', 1.5, mix + ' -DABS_WEIGHTS'),
    ]
    sel = os.environ.get('CASES'); bad = 0
    for i, c in enumerate(cases):
        if sel and str(i) not in sel.split(','): continue
        bad += not run(c[0], c[1], c[2], c[3], seeds)
    print('all cases passed' if not bad else '%d case(s) FAILED' % bad); sys.exit(1 if bad else 0)
