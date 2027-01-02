#!/usr/bin/env python3
"""Timed block heat bath in the defect (open-walk) ensemble, compared with exact diagonalization.

Run from the repository root:  python3 tests/check_timed_block_defect.py [seeds]
Checked in the ensemble Z_tau = Tr(P_tau exp(-beta H)): the mean expansion order,
<q> = d ln Z_tau / d ln gamma for H = D_0 + gamma * (off-diagonal part), and, for the transverse-field chain,
the stage ratios E_tau[X_g] = <X_{tau xor g}> / <X_tau>. A case passes within 4.5 standard errors (seed scatter).
When the sign of the weight varies, the mean order has no simple exact value; it is then compared with the
reference run of the same model made with the ordinary updates.
"""
import os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CXX = os.environ.get('CXX', 'g++')
PAULI = {'X': np.array([[0, 1], [1, 0]], complex), 'Y': np.array([[0, -1j], [1j, 0]]),
         'Z': np.array([[1, 0], [0, -1]], complex), 'I': np.eye(2, dtype=complex)}

def model(path):
    terms = []
    for line in open(path):
        t = line.split()
        if t: terms.append((complex(t[0].replace('i', 'j')), [(int(t[k]), t[k + 1]) for k in range(1, len(t), 2)]))
    n = max(i for _, ops in terms for i, _ in ops)
    def op(ops):
        m = np.array([[1]], complex); d = dict(ops)
        for i in range(n, 0, -1): m = np.kron(m, PAULI[d.get(i, 'I')])
        return m
    D = sum((c * op(ops) for c, ops in terms if all(p == 'Z' for _, p in ops)), np.zeros((2**n, 2**n), complex))
    V = sum((c * op(ops) for c, ops in terms if not all(p == 'Z' for _, p in ops)), np.zeros((2**n, 2**n), complex))
    return n, D, V, op

def expm(H, beta):
    e, v = np.linalg.eigh(H); return (v * np.exp(-beta * (e - e.min()))) @ v.conj().T, e.min()

def exact(path, beta, tau, single_flips):
    n, D, V, op = model(path); P = op([(i + 1, 'X') for i in tau])
    lnZ = lambda g: (lambda r: np.log(abs(np.trace(P @ r[0]).real)) - beta * r[1])(expm(D + g * V, beta))
    h = 1e-4; ref = {'q': (lnZ(1 + h) - lnZ(1 - h)) / (2 * h)}
    if single_flips:
        rho = expm(D + V, beta)[0]; base = np.trace(P @ rho).real
        for g in range(n): ref['X%d' % g] = np.trace(P @ op([(g + 1, 'X')]) @ rho).real / base
    return ref

REFERENCE = {}

def run(name, hfile, beta, word, tau, flags, seeds, single_flips=False, proposal=None):
    d = tempfile.mkdtemp()
    try:
        for f in os.listdir(ROOT):
            if f.endswith(('.cpp', '.hpp')): shutil.copy(os.path.join(ROOT, f), d)
        p = open(os.path.join(d, 'parameters.hpp')).read()
        open(os.path.join(d, 'parameters.hpp'), 'w').write(re.sub(r'#define beta .*', '#define beta   %r' % beta, p))
        subprocess.run([CXX, '-O3', '-std=c++11', '-w', '-o', 'prepare.bin', 'prepare.cpp'], cwd=d, check=True)
        subprocess.run(['./prepare.bin', hfile], cwd=d, check=True, stdout=subprocess.DEVNULL)
        extra = []
        if proposal:
            # Fail if the new kernel never changes the configuration.
            path = os.path.join(d, 'PMRQMC.cpp')
            src = open(path).read()
            assert src.count('double last_ckpt =') == 1
            open(path, 'w').write(src.replace('double last_ckpt =', 'if(!v37_changes) return 9; double last_ckpt ='))
            extra = ['-DPMR_V37', '-I', proposal, os.path.join(proposal, 'closed_proposal.cpp')]
        subprocess.run([CXX, '-O3', '-std=c++17', '-w', '-DEXACTLY_REPRODUCIBLE', '-DDEFECT'] + flags.split() + extra + ['-o', 'q.bin', 'PMRQMC.cpp'], cwd=d, check=True)
        def one(s):
            w = os.path.join(d, 'r%d' % s); os.mkdir(w); open(os.path.join(w, 'defect.txt'), 'w').write(word + '\n')
            out = subprocess.run([os.path.join(d, 'q.bin'), str(s)], cwd=w, check=True, capture_output=True, text=True).stdout
            rows = open(os.path.join(w, 'stage_bins.txt')).read().split('\n'); head = rows[0].split()
            a = np.array([[float(x) for x in r.split()] for r in rows[1:] if r.strip()]).mean(0)
            return dict(zip(head, a)), out
        with ThreadPoolExecutor(min(seeds, os.cpu_count() or 1)) as ex: res = list(ex.map(one, range(seeds)))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    ref = exact(hfile, beta, tau, single_flips); worst = 0; rows = []
    m = re.search(r'Timed block update: (.*)', res[0][1]); info = m.group(1) if m else ''
    signed = abs(abs(np.mean([r['sgn'] for r, _ in res])) - 1) > 1e-12; qs = np.array([r['q'] for r, _ in res])
    if signed:
        del ref['q']; key = (hfile, word)
        if key in REFERENCE:
            o = REFERENCE[key]; se = np.sqrt(qs.var(ddof=1) / len(qs) + o.var(ddof=1) / len(o)); zs = (qs.mean() - o.mean()) / se
            worst = abs(zs); rows.append('    %-4s %12.6f   reference %12.6f +- %.6f (combined)   z %+.2f' % ('q', qs.mean(), o.mean(), se, zs))
        else: REFERENCE[key] = qs; rows.append('    q    %12.6f (kept as the reference for this model)' % qs.mean())
    for k in ref:
        a = qs if k == 'q' else np.array([r[k] / r['sgn'] for r, _ in res]); se = a.std(ddof=1) / np.sqrt(len(a)); zs = (a.mean() - ref[k]) / se
        worst = max(worst, abs(zs)); rows.append('    %-4s %12.6f +- %.6f   exact %12.6f   z %+.2f' % (k, a.mean(), se, ref[k], zs))
    ok = worst < 4.5
    print('%s  %-40s beta %-4g sign %.3f  max|z| %.2f\n    [%s]' % ('PASS' if ok else 'FAIL', name, beta, np.mean([r['sgn'] for r, _ in res]), worst, info))
    if not ok or os.environ.get('VERBOSE'): print('\n'.join(rows))
    sys.stdout.flush(); return ok

if __name__ == '__main__':
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ex = os.path.join(ROOT, 'examples'); tb = os.path.join(ROOT, 'tests', 'timed_block')
    chain = os.path.join(ROOT, 'examples_canonical', 'tfim8_stage', 'H.txt')
    if len(sys.argv) > 2:
        lib = os.path.abspath(sys.argv[2])
        flags = '-DTsteps=10000 -Dsteps=150000 -DstepsPerMeasurement=2'
        good = [run('tfim4 tau=X1 v37 ' + mix, ex + '/H_tfim4.txt', 1.0, '1', [1],
                    flags + ' ' + mix, seeds, True, lib) for mix in ('', '-DTIMED_BLOCK')]
        sys.exit(0 if all(good) else 1)
    base = '-DTsteps=100000 -Dsteps=2000000'; mix = '-DTIMED_BLOCK ' + base
    only = '-DTIMED_BLOCK -DTIMED_BLOCK_ONLY -DTsteps=2000 -Dsteps=100000 -DstepsPerMeasurement=1'
    # word = operator indices as in defect.txt; tau = the 0-based qubits it flips
    cases = [
        ('chain8 tau=X3X4 ordinary (reference)', chain, 4.0, '3 4', [3, 4], base, True),
        ('chain8 tau=X3X4 timed', chain, 4.0, '3 4', [3, 4], mix, True),
        ('chain8 tau=X3X4 timed only', chain, 4.0, '3 4', [3, 4], only, True),
        ('chain8 tau=X0 timed only', chain, 4.0, '0', [0], only, True),
        ('tfim4 tau=X1 timed only', ex + '/H_tfim4.txt', 1.0, '1', [1], only, True),
        ('triangular ZZ+XX L=3 tau=op0 ordinary (reference)', ex + '/H_triangular_ZZ+XX_L=3.txt', 1.0, '0', None, base, False),
        ('triangular ZZ+XX L=3 tau=op0 timed', ex + '/H_triangular_ZZ+XX_L=3.txt', 1.0, '0', None, mix, False),
        ('triangular ZZ+XX L=3 tau=op0 timed only', ex + '/H_triangular_ZZ+XX_L=3.txt', 1.0, '0', None, only, False),
        ('mixed3 tau=op0 ordinary (reference)', tb + '/H_mixed3.txt', 1.5, '0', None, base, False),
        ('mixed3 tau=op0 timed (complex, signed)', tb + '/H_mixed3.txt', 1.5, '0', None, mix, False),
        ('mixed3 tau=op0 timed only', tb + '/H_mixed3.txt', 1.5, '0', None, only, False),
    ]
    sel = os.environ.get('CASES'); bad = 0
    for i, c in enumerate(cases):
        if sel and str(i) not in sel.split(','): continue
        tau = c[4]
        if tau is None:  # read the qubits of operator 0 from the generated header
            d = tempfile.mkdtemp(); shutil.copy(os.path.join(ROOT, 'prepare.cpp'), d)
            subprocess.run([CXX, '-O3', '-std=c++11', '-w', '-o', 'prepare.bin', 'prepare.cpp'], cwd=d, check=True)
            subprocess.run(['./prepare.bin', c[1]], cwd=d, check=True, stdout=subprocess.DEVNULL)
            bits = re.search(r'P_matrix\[Nop\] = \{std::bitset<N>\("([01]+)"\)', open(os.path.join(d, 'hamiltonian.hpp')).read()).group(1)
            tau = [k for k, ch in enumerate(reversed(bits)) if ch == '1']; shutil.rmtree(d)
        bad += not run(c[0], c[1], c[2], c[3], tau, c[5], seeds, c[6])
    print('all cases passed' if not bad else '%d case(s) FAILED' % bad); sys.exit(1 if bad else 0)
