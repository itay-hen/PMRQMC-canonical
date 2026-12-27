# PMRQMC with canonical off-diagonal estimators

This is a modified version of the public PMR-QMC code of L. Barash, A. Babakhani and I. Hen,
"A quantum Monte Carlo algorithm for arbitrary spin-1/2 Hamiltonians", Phys. Rev. Research 6, 013281 (2024),
https://github.com/LevBarash/PMRQMC (version 1.0, commit c7b8d49). The original instructions are in
[readme_upstream.md](readme_upstream.md) and still apply. The first commits of this repository are the upstream
history; `git diff c7b8d49` shows every change made here.

The changes implement the estimators of the accompanying paper (in preparation): "Off-diagonal observables in
permutation matrix representation quantum Monte Carlo: unbiased estimators, staging, and finite-temperature
real-time correlators". Comments in the code refer to it as "the note".

## What changed

All changes are in `mainQMC.hpp` and `PMRQMC.cpp` (the timed block heat bath, item 5, is in `timed_block.hpp`); `parameters.hpp` only gained `#ifndef` guards so that
`Tsteps`, `steps` and `stepsPerMeasurement` can be set with `-D` flags.

1. **Word-marginalized estimator for custom observables (default).** The public estimator of an off-diagonal term
   uses one fixed word (operator sequence) chosen by `prepare.cpp`. It is biased when that word is blocked by zeros of
   the diagonal factors at some basis states, and it divides by the number of orderings even when only some are
   allowed; for X1 X3 on a 4-site Heisenberg ring it returns exactly half the true value. The new estimator sums over
   all words of the minimal length that connect the window's endpoints, stored once in a trie at start-up, and is
   unbiased whenever every basis state in the support has a valid completion. Optional longer window lengths per
   observable can be listed in `rb_levels.txt` (lines `Oxxx.txt L2 L3 ...`); the estimator then uses, for each end
   state, the shortest listed length that has a completion. Compile with `-DPUBLIC_ESTIMATOR` to get the original
   estimator back. The number of measurements at which each observable's window matched ("fired") is printed.
2. **Defect (open-walk) ensembles and the stage estimator** (`-DDEFECT`). Samples walks from y to P_tau y instead of
   closed walks, for staged measurement of long off-diagonal strings: Z_tau/Z = <P_tau> is built from a chain of
   single-generator ratios. See "Staging" below.
3. **Rotation-averaged stage estimator** (`-DDEFECT -DSTAGE_ROT`). Averages the stage estimator over the 2q base
   points of the open walk (unbiased by construction). Window divided differences are evaluated by a contour
   integral; `ROT_MF` (default 3) sets the number of quadrature nodes, and the `rotchk` column reports the relative
   deviation of the rotation-0 weight from the code's weight (about 1e-10 or better).
4. **Sampler and bookkeeping options.**
   - `-DINIT_SZ0`: random initial state with N/2 up spins. `-DNO_SPIN_FLIP`: disable single spin flips, so a
     U(1)-symmetric model stays in one S^z sector (use the two together to sample S^z = 0).
   - `-DREAD_INIT_CONFIG`: start from `init_config.txt` (format of `final_config.txt`, written at the end of every
     run: basis state, q, operator indices); `-DINIT_REPEAT=k` repeats the operator sequence k times, which starts a
     run at beta from an equilibrated configuration at beta/k.
   - `bins.txt` (per-bin means of the sign, q, m^2 and every observable) for jackknife analysis of derived quantities;
     periodic checkpoints every `CHECKPOINT_SECONDS` CPU seconds (default 600) when `SAVE_UNFINISHED_CALCULATION` is on.
     The checkpoint format differs from upstream.
   - `RB_MAX_WORDS` (default 2e6): limit on the number of words per window length.

5. **Timed block heat bath** (`-DTIMED_BLOCK`, opt-in). See the next section.

C++17 is needed for `-DDEFECT`; the closed-walk build also compiles with C++11. `beta` must be set in
`parameters.hpp` (a `-Dbeta=...` flag clashes with a name in `<random>`). The MPI driver `PMRQMC_mpi.cpp` is
unchanged and was not tested with the new code.

## Timed block heat bath (`-DTIMED_BLOCK`)

An optional update for closed walks, in `timed_block.hpp`. It is off by default; without the flag the program and its
random stream are unchanged. The update lifts the closed walk to event times drawn from their exact conditional law,
redraws the root value and the complete history of a small block of spins given the history of all other spins, and
discards the times. The block is redrawn by a heat bath: virtual events are added at a rate that makes the total
diagonal rate constant, and the block states on the resulting grid are resampled from the product of transfer matrices
with periodic closure. Operators that act inside the block are created and removed freely; an operator that also acts
outside the block stays at its time but may be exchanged for another operator with the same action outside. The
construction follows `trajectory.hpp` of [upmr-qmc](https://github.com/itay-hen/upmr-qmc).

The heat bath targets the product of the |d_k| and the time-ordered exponential weight. When the program samples
|Re(prod d_k)| (the default) and some coefficient is complex, each block draw is accepted with the ratio of the
|cos| of the phases, which restores the program's own weight; with real coefficients or `-DABS_WEIGHTS` every draw is
accepted.

Options (all `-D` flags):
`TIMED_BLOCK_PERIOD` is the number of ordinary updates between calls (default N);
`TIMED_BLOCK_DRAWS` is the number of block draws per call, which share one lift (default N);
`TIMED_BLOCK_CAP` is the largest block dimension (default 4: single spins and the pairs on which a two-spin operator acts);
`TIMED_BLOCK_SLACK` is the extra virtual rate (default 1);
`TIMED_BLOCK_ONLY` replaces the ordinary updates, so that each call of `update()` is one lift and its block draws.
`TIMED_BLOCK_ONLY` is meant for tests. It is irreducible only when the block moves can create every operator cycle,
which holds for single-spin flip operators on every spin but fails, for example, for four two-spin operators on a ring.
The update works with the composite update, with `-DWORM_UPDATE` and with `-DDEFECT`. In the defect ensemble the walk
runs from y to P_tau y, and the block's chain ends in its start state shifted by the part of tau inside the block.
A run prints one line of counters (lifts, block draws, root changes, rejections).

    g++ -O3 -std=c++17 -DTIMED_BLOCK -o PMRQMC.bin PMRQMC.cpp

`python3 tests/check_timed_block.py` builds sixteen cases, two of them reference runs with the ordinary updates (transverse-field, XX, rotated Heisenberg, a signed model and
a three-spin model with complex coefficients; mixed with the ordinary updates, alone, with the worm update and with
`ABS_WEIGHTS`) and compares six observables in each with exact diagonalization. On a 16-spin triangular
transverse-field model at beta = 4 (mean q = 67) the default settings reduced the variance of the energy at equal CPU
time by a factor between 39 and 63 in one comparison of eight runs each; this is one model and not a general figure.
`python3 tests/check_timed_block_defect.py` does the same in the defect ensemble: the stage ratios of the transverse-field
chain and the mean expansion order against exact values, and for models whose weight changes sign the mean order
against a run with the ordinary updates.
The counter of calls is not checkpointed, and the MPI driver was not tested with the update.

## Staging

With `-DDEFECT` the run needs `defect.txt` in the working directory. Line 1 is a word: indices (0-based, in the order
of `P_matrix` in `hamiltonian.hpp`) of Hamiltonian permutations whose product is P_tau; it is inserted into the
initial configuration. Further optional lines `name zmask phase` define diagonal factors measured in the ensemble
(`zmask`: character k is `1` where the target string has Y or Z on qubit k).

At the end the run writes `stage_bins.txt`, one row per bin, with columns
`sgn q X0.. X2_0.. hit0.. A0.. <targets> Xp0.. rotchk`. For each Hamiltonian permutation g:
- `Xg / sgn` estimates E_tau[X_g] = Z^{(g)}_{tau g} / Z_tau, the restricted ratio of the paper (walks whose last step
  is g, with weight of the walk without that step);
- `Ag / sgn` estimates A_g, the probability that step g is open at the endpoint. With A_g measured in the tau g
  ensemble, Z_tau / Z_{tau g} = A_g(tau g) / E_tau[X_g]. Along a path id = tau_0, tau_1 = tau_0 g_1, ..., tau_l = tau,
  <P_tau> = prod_k A_{g_k}(tau_{k-1}) / E_{tau_k}[X_{g_k}] (paper, Eq. (7) and Theorem 6);
- `X2_g` is the second moment (relative variance), `hitg` the fraction of measurements whose last step is g;
- `Xpg` is the single-configuration estimator (equal to `Xg` unless `STAGE_ROT` is on).

Errors should come from independent runs or a jackknife over bins. Defect ensembles can decorrelate slowly; check
the drift of q over the run and compare errors from the scatter of independent seeds with the within-run errors.

## Examples (`examples_canonical/`)

`ring4/`: 4-site Heisenberg ring, beta = 1 (the default in `parameters.hpp`), observables X1X2, X1X3, X1X2Y3Y4.

    g++ -O3 -std=c++11 -o prepare.bin prepare.cpp
    cd examples_canonical/ring4 && cp ../../*.cpp ../../*.hpp .
    ../../prepare.bin H.txt O_XX12.txt O_XX13.txt O_XXYY.txt
    g++ -O3 -std=c++17 -o PMRQMC.bin PMRQMC.cpp && ./PMRQMC.bin

Exact values: <X1X2> = -0.647834, <X1X3> = 0.331641, <X1X2Y3Y4> = 0.613201. With `-DPUBLIC_ESTIMATOR` the code's
estimator has expectation 0.165821 for X1X3 (exactly half) and 0.455727 for X1X2Y3Y4.

`tfim8_stage/`: open transverse-field Ising chain, H = -sum Z_i Z_{i+1} - 1.5 sum X_i, 8 sites; set
`#define beta 4.0` in `parameters.hpp`. `defect.txt` = `3 4` gives tau = X_3 X_4 (0-based qubits; permutation k is
X on qubit k here).

    ../../prepare.bin H.txt && g++ -O3 -std=c++17 -DDEFECT -o stage.bin PMRQMC.cpp && ./stage.bin

E_tau[X_g] = <X_{tau xor g}>/<X_tau> (A_g = 1 here): exact 0.94190, 0.89593, 0.99734, 1.01474, 1.01474, 0.99734,
0.89593, 0.94190 for g = 0..7 (Jordan-Wigner). Sixteen runs of 1e7 updates reproduce them to 0.15%; a single default
run scatters by a few percent.

## License

The original code is licensed under a Creative Commons Attribution 4.0 International License
(http://creativecommons.org/licenses/by/4.0/), as stated in its source headers; the modifications are released under
the same license. Please cite Barash, Babakhani and Hen (2024) for the code and the paper above for the estimators.

## Optional v37 proposals

Use the [UPMR general source at 516ad80](https://github.com/itay-hen/upmr-qmc/tree/516ad8072888e6a75753be344e20125e0c0623ae/general) from [upmr-qmc PR 1](https://github.com/itay-hen/upmr-qmc/pull/1). Set UPMR_GENERAL to that directory's absolute path. The usual build remains independent of it.

For the opt-in build, use C++17 or newer, add the flags below and link the indicated source as a separate translation unit. The tests below build directly from this path. No network access is needed at run time.

    -DPMR_V37 -I"$UPMR_GENERAL" "$UPMR_GENERAL/closed_proposal.cpp"

The extra step uses the v37 word moves, including separated pairs, group refresh and a head worm with open rotation, both block samplers, exchange clusters, bridges, split/join, composite edits and Euler tours where applicable. It samples an auxiliary closed-word law with weight 1/q!. The host tests the full native target ratio with the reverse proposal correction log(q_new!) − log(q_old!). Open endpoints and unsupported proposals are rejected. Keep the native moves for connectivity. The block and cluster proposals need suitable supports and are subject to the dimension caps in the linked implementation. These small-system checks establish no speedup.

The worm now honors NO_SPIN_FLIP. Combine it with INIT_SZ0 for the zero-magnetization trace of a conserving model. Prior builds could accept a single-spin root flip with both options enabled. Check old build records before using fixed-sector estimates. The optional v37 proposal is attempted on one eighth of ordinary update calls and rejects magnetization changes under NO_SPIN_FLIP. The host evaluates its absolute real weight. For DEFECT choose a prefix length uniformly from zero through q. Reject nonclosing prefixes and keep the suffix unchanged. The factorial correction uses the two prefix lengths. Multiply by (q_old+1)/(q_new+1) to account for marking the reverse prefix.

Timed updates now mask the periodic or defect-twisted transfer product by the current total magnetization before drawing a new root under NO_SPIN_FLIP. This also covers nonzero magnetization sectors. The original implementation could leave the sector even after one block draw.

    python3 tests/sector_ed.py
    python3 tests/sector_ed.py "$UPMR_GENERAL"
    python3 tests/check_timed_block_defect.py 12 "$UPMR_GENERAL"

The last command checks the mean expansion order and all four stage ratios on a four-site open walk with and without timed blocks. The sector test checks 64 fresh initializations, followed by ten independent chains on the four-site Heisenberg ring. It checks the root magnetization after every update and compares energy and diagonal energy with diagonalization in the six-state sector.
