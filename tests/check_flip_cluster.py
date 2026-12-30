#!/usr/bin/env python3
"""Compare the spin-flip cluster heat bath (-DFLIP_CLUSTER) with exact diagonalization.

Run from the repository root:  python3 tests/check_flip_cluster.py [seeds]
Cases, seeds and the pass criterion are those of tests/check_timed_block.py (4.5 standard errors, scatter over seeds).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_timed_block import run, ROOT

if __name__ == '__main__':
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    ex = os.path.join(ROOT, 'examples'); tb = os.path.join(ROOT, 'tests', 'timed_block'); fc = os.path.join(ROOT, 'tests', 'flip_cluster')
    mix = '-DFLIP_CLUSTER -DTsteps=100000 -Dsteps=2000000'
    only = '-DFLIP_CLUSTER -DFLIP_CLUSTER_ONLY -DTsteps=2000 -Dsteps=100000 -DstepsPerMeasurement=1'
    cases = [
        ('four (fields, frustration, ZZZ) flip only', fc + '/H_four.txt', 1.3, only),
        ('four flip', fc + '/H_four.txt', 1.3, mix),
        ('tfim4 flip only', ex + '/H_tfim4.txt', 1.0, only),
        ('tfim4 flip only', ex + '/H_tfim4.txt', 3.0, only),
        ('tfim4 flip', ex + '/H_tfim4.txt', 1.0, mix),
        ('tfim4 flip with worm update', ex + '/H_tfim4.txt', 1.0, mix + ' -DWORM_UPDATE'),
        ('tfim4 flip with timed block', ex + '/H_tfim4.txt', 1.0, mix + ' -DTIMED_BLOCK'),
        ('mixed3 flip (complex, signed, pinned)', tb + '/H_mixed3.txt', 1.5, mix),
        ('mixed3 flip, ABS_WEIGHTS', tb + '/H_mixed3.txt', 1.5, mix + ' -DABS_WEIGHTS'),
    ]
    sel = os.environ.get('CASES'); bad = 0
    for i, c in enumerate(cases):
        if sel and str(i) not in sel.split(','): continue
        bad += not run(c[0], c[1], c[2], c[3], seeds)
    # a model without a single-spin operator must be refused
    if not sel:
        import subprocess
        try: run('neg triangle 1 (no single-spin operator)', ex + '/H_neg_triangle_1.txt', 1.0, mix, 1); print('FAIL  refusal expected'); bad += 1
        except subprocess.CalledProcessError as e: print('PASS  model without a single-spin operator is refused')
    print('all cases passed' if not bad else '%d case(s) FAILED' % bad); sys.exit(1 if bad else 0)
