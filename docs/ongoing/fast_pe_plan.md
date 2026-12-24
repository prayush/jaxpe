---
layout: default
title: Plan — Fast Bayesian PE and the GPry route
nav_order: 0
parent: Ongoing
---

# Plan: fast Bayesian PE in jaxpe, shared with the GPry route

*Last updated: 2026-12-21. This file is the source of truth for the plan and its progress.
The status page shown in Claude is generated from it; edit the tables here, not the page.
Status values: `done`, `in progress`, `next`, `not started`, `blocked`.*

## Goal

Make stochastic-sampling Bayesian parameter estimation fast enough for third-generation
event rates, as an auditable alternative to amortised neural posterior estimation.
The yardstick is Alvey et al., "What's the speed limit for classical gravitational wave
inference?" (arXiv:2612.28780) and its code `gwsl`: GW150914 with IMRPhenomD in 0.49 s on
one GPU. Total time is written as $$T = N_L / R$$, the number of likelihood calls over the
call rate, and every result below reports both factors.

Two tracks share one core. Track A makes cheap-model PE fast by direct sampling. Track B
reuses the same pieces inside the GPry surrogate loop for expensive waveform models
([design note](gpry_fusion_design.md)). Track A's output, a cheap-model posterior in
seconds to minutes, is Track B's starting point.

## Decisions

- **2026-12-21.** Work happens on the fork `prayush/jaxpe` (remote `self`).
- **2026-12-21.** HMC plus flow is tuned thoroughly first, with the aim of beating
  differential evolution. No sampler replaces it as the default before the tuned numbers exist.
- **2026-12-21.** `GlobalLocalConfig` defaults stay as they are. The tuned schedule is the
  preset `GlobalLocalConfig.short_adaptation()`. The condition for changing defaults was
  that a second problem shows the same benefit; the neutron-star test did not.
- **2026-12-21.** `gwsl` has no licence file, so its ideas are reimplemented and its code is
  not copied.

## Measured so far

All on GW150914, IMRPhenomD, 12 parameters, phase marginalised, one seed unless stated.
jaxpe numbers are from one A40 in double precision.

| Quantity | jaxpe | gwsl | Note |
|---|---|---|---|
| Likelihood parity | max error 1e-3 in ln L over 40 points | reference | segment-relative times required |
| Dense run, 100 chains | 666 s with compile, R-hat 1.23, 5.4 mbit | 0.49 s (RTX 4500 Ada, published) | 5.6e6 gradient calls |
| Same problem on 16 CPU cores | not run | 1.7 s (run here) | ln Z 261.3 |
| Relative binning, 1,000 chains | 75 s compile-free, R-hat 1.66, 40 mbit | — | not converged; mixing is the limit |
| Relative binning, 1,000 chains, 50 short adapting loops (run A) | 235 s with compile, 2.5 mbit, R-hat 1.18 (declination; others at most 1.05) | — | 2.0e7 gradient calls; HMC acceptance 0.66, flow jumps 30% |
| Run C: as run A plus 40 flow epochs and 30 leapfrog steps | 462 s with compile, 2.6 mbit, R-hat 1.010 | — | 6.0e7 gradient calls; smallest effective sample size 107,000 |
| Shortened runs E to H: 20 to 35 loops, 1,000 to 3,000 chains | 34 to 56 s compile-free, 68 to 274 mbit, R-hat 1.9 to 3.9 | — | not converged: burn-in from prior draws is unfinished |
| Hessian mass matrix and start at the fiducial point, 12 to 35 loops (runs I to K) | 23 to 61 s compile-free; masses within 3.5 mbit, right ascension 82 to 157 mbit | — | sky ring not explored from a tight start |
| Detector-frame sky, prior-draw start, 100 loops (run O) | 140 s compile-free, 2.6 mbit, R-hat 1.04 | — | 2.0e7 gradient calls; validates the coordinate map |
| Detector-frame sky plus Hessian start, 35 loops (run L) | 57 s compile-free, 8.7 mbit (individual spins; all others under 4), R-hat 1.09 | — | 7.0e6 gradient calls |
| Same, 20 loops (run M) | 34 s compile-free, 11.3 mbit | — | 4.0e6 gradient calls |
| Direct aligned spins (10-D), detector-frame sky, prior-draw start, 100 loops (run P) | 135 s compile-free, 2.3 mbit, R-hat 1.011 | — | 2.0e7 gradient calls; flow jumps accept 52% |
| Same coordinates plus Hessian start, 35 loops (run Q) | 55 s compile-free, 5.0 mbit, R-hat 1.09 | — | 7.0e6 gradient calls, about the reference code's call count |
| Run Q time split (35 loops, profiled per block) | before the rate work 53.5 s: HMC 20.5, flow fits 23.2, flow jumps 9.0 (the last two mostly recompilation); after it 9.6 s: HMC 3.4, flow fits 5.2, jumps 0.3, other 0.9 | — | the earlier estimate of 38/13/4 s from switching parts off was wrong |
| Run Q without flow jumps | 32.7 mbit, R-hat 4.1 | — | the flow jumps are needed at this budget |
| Runs P and Q over 3 seeds | P: 2.0 to 2.3 mbit, R-hat 1.011 to 1.022; Q: 3.3 to 5.0 mbit, R-hat 1.07 to 1.09 | seed pairs differ by about 3 mbit | jaxpe seed pairs differ by 0.5 mbit (P) and 1.4 mbit (Q) |
| Long loops with per-segment step-size updates (runs X, Z) against per-loop control (Y), 10 adapting loops of 100 | 8.8 and 18.3 mbit against 17.4 mbit; R-hat 1.21 to 1.24 | — | same 2.0e7 calls as run P (2.3 mbit); step-size update frequency alone does not explain run P |
| Neutron star in Cosmic Explorer, 4-D, start at mode, fixed Laplace scale: three schedules | R-hat 1.19 to 1.20 for all three; flow jumps accept 5 to 10% | — | no schedule better; none converged with 10 leapfrog steps |
| Gradient rate, dense | 1.8e4 per s at batch 1e4 | — | 3,505 frequencies |
| Gradient rate, relative binning | 7.3e5 per s at batch 1e4 | — | 61 bins |
| Value rate, relative binning | 1.9e6 per s at batch 1e5 | above 1e7 per s (estimate) | estimate from 7.4e6 calls in 0.49 s |
| Relative-binning error | mean +0.02, std 0.03 in ln L | — | reweight to dense keeps 99.9% |
| Flow jump acceptance | about 1% | — | flow undertrained |
| Run Q after the rate work: mixed-precision likelihood, single-precision flow, no recompilation (3 seeds) | 9.6 to 9.9 s compile-free, 3.3 to 3.8 mbit, R-hat 1.07 to 1.08 | 0.49 s | fresh process still compiles for about 60 s |
| Gradient rate, relative binning, mixed precision | 1.3e6 per s at batch 1e3, 4.3e6 at 1e4 | — | ln L differs from double by 0.006 (std) |
| Simulated neutron-star binary (two detectors, 256 s, SNR 20), run Q settings, mixed precision | 9.1 s, 1.8 mbit against a long run, R-hat 1.09 | — | reference point is the injected truth; 62 bins |
| Simulated low-mass black-hole binary (chirp mass 8.9, 8 s, SNR 20), run Q settings | 10.5 to 12.8 mbit, R-hat 1.25 to 1.49; 50 loops: 3.6 mbit in 17 s | — | the GW150914 loop count does not transfer |

## The `gwsl` neutron-star ladder against jaxpe

GW170817, IMRPhenomD_NRTidalv2, three detectors, 128 s, 23 to 2048 Hz, sky fixed, 10 sampled
parameters, phase marginalised. `gwsl` times are its published medians on an RTX 4500 Ada.

| `gwsl` rung | Time | What the rung adds | In jaxpe |
|---|---|---|---|
| 2 | 14.7 min | relative binning (564 bins) around a reference found from the data by a search and refits | binning yes; reference is given, not found (S1) |
| 3 | 63 s | binned likelihood in single precision | yes, in the benchmark driver only (S4) |
| 4 | 77 s | coordinates: ln q, effective spin, response-scaled distance, linear-free time | no; Hessian mass matrix and flow instead (S2) |
| 5, 6 | 5.1 s, 4.8 s | differential-evolution nested sampler compiled as one loop; then in single precision | no (decision: tune HMC + flow first); outer loop is Python |
| 7 | 12.0 s | calibration marginalisation (a cost) | no |
| 8 | 13.3 s | binned likelihood as a compiled kernel | no |
| 9 | 9.0 s | single-precision search, cheaper early stages | no analogue |
| 10, 11 | 12.5 s, 7.3 s | latent slice sampler; adaptive number of move blocks | no |
| 12 | 1.2 s | compiled differential evolution, 2,048 live points, single precision | no |

The two large drops are single precision (rung 2 to 3) and the compiled sampler loop (rung 4 to 5).
jaxpe has the first. `gwsl` times include finding the reference (about 0.75 s at rung 12); jaxpe
times so far do not.

## Shared core

| ID | Task | Gate | Status | Evidence |
|---|---|---|---|---|
| S1 | Reference waveform found from the data, then exact reweighting to the dense likelihood | no injected truth used anywhere | not started | truth-centred today: `cli.py:626`, `cli.py:728` |
| S2 | Decorrelating coordinates as a bijector layer: ln chirp mass, ln q or signed mass difference, chi_eff, scaled distance, detector-frame sky, linear-free time | fewer calls at equal accuracy | in progress | detector-frame sky and arrival time: right ascension error 82 to 2.3 mbit at 35 loops; direct aligned spins bring the worst parameter from 8.7 to 5.0 mbit (run Q). Sky frame and `AlignedSpin` are now in jaxpe with tests (`jaxpe/gw/transforms.py`, `jaxpe/core/priors.py`); mass, distance and linear-free time coordinates remain |
| S3 | Mode-by-mode relative binning and analytic phase marginalisation over cached modes | error below 0.1 in ln L against dense | not started | 22-mode version works in the benchmark driver |
| S4 | Mixed precision: single for binned sums, double for summary data | posterior unchanged within seed noise | in progress | works in the benchmark driver: 0.006 in ln L against double, gradient rate 4 to 6 times higher; not yet in the library likelihood classes |
| S5 | Benchmark harness in the repo reporting calls, rate and divergence from a reference | one command reproduces the table above | in progress | lives outside the repo in `gwsl-baseline/h2h` |
| S6 | Validation ladder: Gaussian-noise injections with PP tests, real events against LVK samples | PP uniform; divergence at the seed-noise floor | not started | campaign runs are zero-noise |

## Track A: direct sampling for cheap models

| ID | Task | Gate | Status | Evidence |
|---|---|---|---|---|
| A0 | Head-to-head baseline against `gwsl` on an identical problem | parity of likelihood, priors and data | done | table above |
| A1a | Adaptation schedule: many short adapting loops; separate step-size and scale updates | acceptance at target; R-hat below 1.01 | done | 50 loops of 20 local steps: acceptance 0.66 at target; declination R-hat cured by the S2 sky coordinates |
| A1b | Flow training: epochs, schedule, buffer, architecture | jump acceptance above 10% | in progress | 45 to 52% in the new coordinates; removing jumps degrades 5.0 to 32.7 mbit; training costs about a quarter of loop time |
| A1c | Trajectory length and acceptance target | fewest gradient calls per effective sample | in progress | runs A to D all give about 500 gradients per effective sample; sweep 2 shrinks the budget |
| A1d | Dense mass matrix from the reference waveform's Fisher matrix | adaptation phase shortened | done | `jaxpe.sampler.laplace_init`; with the S2 coordinates gives 3.3 to 5.0 mbit in 35 loops |
| A1e | Ensemble-adapted HMC (ChEES or MEADS style) | better than A1c at 1,000+ chains | not started | |
| A1g | Stopping rule from convergence (jump acceptance plateau, R-hat) instead of fixed loop counts | same rule reaches the seed-noise floor on GW150914, GW170817 and a low-mass black-hole binary | next | fixed 35 loops: 3.5 mbit on GW150914, 1.8 on a simulated neutron-star binary, 10.5 on a simulated low-mass black-hole binary |
| A1f | Tuned result: 3 seeds, R-hat below 1.01, under 5 mbit against reference | reported with calls and rate | in progress | run P: under 2.3 mbit on 3 seeds, R-hat 1.011 to 1.022, 2.0e7 calls, 135 s; R-hat gate missed narrowly |
| A2 | Rerun the tuned sampler in the S2 coordinates | fewer calls at equal accuracy | not started | |
| A3 | Baselines to beat: differential-evolution ensemble and nested sampling; tempered sequential Monte Carlo as the one alternative engine | head-to-head on total time, after A1f | not started | |
| A4 | Reference found from data (S1) feeding relative binning and initialisation | no truth input | not started | |
| A5 | Single precision and fusing waveform with likelihood inside JAX; decide on custom kernels only from the measured rate | rate measured against batch size | in progress | run Q 53.5 s to 9.6 s at 3.3 to 3.8 mbit (3 seeds): mixed-precision likelihood, single-precision flow, recompiles removed; flow fits are now the largest block (5.2 s) |
| A6 | Higher modes, precession, then long 3G signals with full extrinsics | ladder S6 passes per rung | not started | |

## Track B: GPry for expensive models

| ID | Task | Gate | Status | Evidence |
|---|---|---|---|---|
| B0 | Profile one marginal-likelihood call: waveform, extrinsic integral, overhead | split measured for ESIGMA and one EOB model | next | about 20 s per call in the campaign; split unknown |
| B1 | Large-batch GPU extrinsic integral over binned cached modes; stop accepting low effective sample size | noise below 0.1 in ln L | not started | uses S2, S3, S4 |
| B2 | Bounds and initial design from the Track A cheap-model posterior | no truth-centred bounds | not started | uses S1, A4 |
| B3 | GP in decorrelated coordinates with the cheap-model marginal likelihood as mean | fewer expensive calls to converge | not started | design note Phase 2 |
| B4 | Batched GPU acquisition sampler in `jax_acquisition.py` | design note Gate G2.5: at least 2 times faster, same proposals | not started | acquisition is 70 to 77% of loop time |
| B5 | No-GP shortcut: reweight the cheap posterior to the expensive model; GP only when effective sample size is poor | decision rule on effective sample size | not started | |
| B6 | Batch acquisition sized to the number of parallel waveform workers | wall time scales with workers | not started | |

## Order of work

1. A1 (tuning) and B0 (profiling), in parallel.
2. S5, then S2 and S3.
3. A1f tuned result, then A2 and A3.
4. S1 and A4, then B2 and B5.
5. S4, A5 and B1, then A6 and the production expensive-model case.

## Risks

- JAX may cap the call rate well below compiled kernels; the paper reports 64 times for
  one waveform. A5 measures this before any kernel work.
- GP difficulty grows with dimension: precessing spins make the intrinsic space 8-D, where
  B5 may matter more than the GP.
- Relative binning for eccentric or strongly precessing signals against a quasi-circular
  reference is untested here.
- Frequency-domain models take absolute GPS time into the waveform phase; on real data the
  parity test only passed with segment-relative times. `likelihood_from_strain` is unchecked.

## Log

- **2026-12-21.** Baseline built: `gwsl` run on CPU here, likelihood parity established,
  jaxpe run on the identical problem (A0).
- **2026-12-21.** Rate measured against batch size; relative binning with 1,000 chains is
  fast but unconverged. Cause read from the code: step size gets one bounded update per
  loop while the scale changes under it, and the flow gets about 2,000 optimiser steps in total.
- **2026-12-21.** Tuning sweep started (A1a to A1c): relative binning, 1,000 chains, four
  configurations changed one at a time.
- **2026-12-21.** Run A (adaptation schedule only): 50 adapting loops of 20 local steps bring HMC
  acceptance to 0.66 and flow-jump acceptance from about 1% to 30%. The posterior matches the
  reference within 2.5 mbit, at the seed-noise floor. Declination R-hat is 1.18, cause not yet
  identified. Call count is 2.0e7 gradients, about 3 times the reference code's value-only count.
- **2026-12-21.** Sweep 1 complete (runs A to D, one seed each). All four match the reference
  within 2.5 to 2.9 mbit. Efficiency is the same across them, about 500 gradient calls per
  effective sample in the worst parameter, so flow epochs, trajectory length and acceptance
  target are second-order here. Run C is the first converged jaxpe result (R-hat 1.010), but it
  produces 107,000 effective samples, far more than needed. Sweep 2 started: fewer loops and
  chains, to find the smallest budget that still converges.
- **2026-12-21.** Sweep 2 complete (runs E to H): every shortened budget fails. With 20 to 35
  loops the step size is still near 0.006 against 0.03 in converged runs, and flow jumps
  accept below 1%. Burn-in from best-of-prior draws needs roughly 10,000 gradient calls per
  chain, so about 1e7 calls at 1,000 chains is the floor for this start. Sweep 3 started:
  dense mass matrix from the Hessian at the fiducial point, chains started there (A1d).
- **2026-12-21.** Sweep 3 complete (runs I to K). The Hessian at the fiducial point has four
  near-flat or negative directions out of twelve. Starting there with a dense mass matrix makes
  chirp mass correct within 3.5 mbit in as few as 12 loops, but right ascension is off by 82 to
  157 mbit: chains do not spread along the two-detector sky ring. Sweep 4 started: sky sampled
  in the detector-pair frame (zenith about the baseline, azimuth along the ring) with arrival
  time at the first detector, a first piece of S2.
- **2026-12-21.** Sweep 4 complete (runs L to O). Sampling the sky in the detector-pair frame
  removes the sky-ring problem: with the Hessian start and 35 loops, right ascension goes from
  82 to 2.3 mbit and the worst parameter is now the individual spins at 8.7 mbit. From prior
  draws at 100 loops the result matches the reference at 2.6 mbit with R-hat 1.04, against 1.18
  before, which also validates the map. Measured sampler throughput is about 1.2e5 gradients
  per second, under half the 3.1e5 the likelihood alone reaches at this batch size, so loop
  overhead (flow training, jump proposals) now costs more than the likelihood. Sweep 5
  started: aligned spins sampled directly with their induced prior, 10 dimensions.
- **2026-12-21.** Sweep 5 complete (runs P to S). Sampling the aligned spins directly with
  their induced prior gives the best results so far: 2.3 mbit and R-hat 1.011 at 100 loops,
  and 5.0 mbit at 35 loops with the Hessian start (7.0e6 gradient calls, 55 s compile-free).
  Call count now matches the reference code's; the remaining gap of about 100 times is rate
  and loop overhead. Sweep 6 started: the 35-loop run with flow jumps and flow training
  switched off in turn, to locate the overhead.
- **2026-12-21.** Sweep 6 complete (runs T to W). Of run Q's 55 s, HMC takes about 38 s, flow
  training about 13 s and flow jumps about 4 s. Without jumps the same budget gives 32.7 mbit
  and R-hat 4.1, so the flow is doing real work. One training epoch per loop saves about 7 s
  at 5.5 mbit. HMC is the main cost, at 1.8e5 gradients per second against 3.1e5 for the
  bare likelihood; the kernel also evaluates the log-posterior once more per step than it
  needs to. Sweep 7 started: seeds 2 and 3 for runs P and Q (A1f).
- **2026-12-21.** Sweep 7 complete: runs P and Q repeated on seeds 2 and 3. Both are
  reproducible. P (prior start, 100 loops) agrees with the reference at 2.0 to 2.3 mbit with
  R-hat 1.011 to 1.022; Q (Hessian start, 35 loops) at 3.3 to 5.0 mbit with R-hat 1.07 to
  1.09. Two jaxpe seeds differ from each other by 0.5 mbit (P) and 1.4 mbit (Q), less than
  the reference code's own seed-to-seed difference of about 3 mbit, so the comparison is now
  limited by the reference samples.
- **2026-12-21.** Ported to jaxpe on branch `fast-pe` of the fork: detector-pair sky
  transforms, the `AlignedSpin` prior and `laplace_init`, each with tests. The benchmark
  driver now calls the library versions and reproduces run Q: 3.4 mbit against the
  reference, 1.3 mbit against the driver-only run, 54 s compile-free.
- **2026-12-21.** Added `GlobalLocalConfig.short_adaptation()` and the option
  `adapt_step_every` (step size updated every k steps inside adapting loops), both tested.
  Tested on two problems. On GW150914 with long loops, per-segment updates hold acceptance
  at 0.65 through adaptation but the runs end at 8.8 and 18.3 mbit against 17.4 mbit for the
  per-loop control and 2.3 mbit for the preset, all at 2.0e7 gradient calls. The earlier
  explanation, that short loops help only by giving the step size more updates, is therefore
  wrong or incomplete: short loops also update the scale and run flow rounds more often
  (20 flow rounds in run P against 4 here). On a neutron-star signal in Cosmic Explorer
  (4-D, start at the mode, fixed Laplace scale) the three schedules are indistinguishable,
  R-hat 1.19 to 1.20, and none converged; the initial step size there happened to be near
  the adapted one, so that test did not stress adaptation. Found that
  `jaxpe.drivers.relative_binning_pe.map_laplace` already provides a Newton search to the
  mode plus Laplace covariance; `laplace_init` overlaps with it and should be reconciled.
- **2026-12-21.** Neutron-star test repeated from a step size ten times too small (0.001).
  All three schedules adapt it to about 0.02 and end at R-hat 1.12 to 1.13, again
  indistinguishable. The adapted step size is 0.02 here against 0.008 when starting from 0.01,
  at the same acceptance near 0.6, so acceptance does not determine the step size uniquely
  on this problem; the larger value mixes better (R-hat 1.12 against 1.19, flow jumps 15 to
  23% against 5 to 10%).
- **2026-12-21.** Rate work, GW150914 run Q (1,000 chains, 35 loops, 7.0e6 gradient calls,
  one A40, compile-free). Each block of the sampler was timed with a device sync. Before:
  53.5 s = HMC 20.5 + flow fit 23.2 + flow jumps 9.0. The earlier split quoted here (HMC
  about 38 s, flow training about 13 s) came from differencing runs and was wrong. HMC
  already runs at the bare gradient rate (3.4e5 per second at 1,000 chains). The flow fit
  was recompiling on every call for two reasons: a new optimizer object per call, and
  shuffling and whitening done as JAX operations on a buffer whose length changes each loop.
  Both fixed in `jaxpe/flows/trainer.py`: flow fit 23.2 s to 11.3 s, run Q 53.5 s to 41.9 s
  at 3.9 mbit, R-hat 1.05. What remains in the fit is about 6.7 ms per optimizer step
  (1,680 steps), which is per-call latency and not arithmetic. Two flow epochs in place of
  eight: 34.5 s, 5.8 mbit, R-hat 1.12. Removing the repeated log-density evaluation in the
  HMC kernel changed HMC time by nothing measurable (20.5 s to 20.6 s).
- **2026-12-21.** Chains against steps at the same 7.0e6 calls. 4,000 chains with 5 steps
  per loop: HMC 12.0 s (5.9e5 per second) but flow jumps 15.0 s, total 39.0 s, 5.0 mbit,
  R-hat 1.08; no net gain over 1,000 chains. With two epochs it reached 31.5 s but R-hat
  1.83 on distance (7.6 mbit), so that setting is rejected. 10,000 chains with 14 or 7
  loops: 13.7 and 15.7 mbit, R-hat 1.21 and 1.26; too few steps per chain.
- **2026-12-21.** Single-precision ceiling for the relative-binning posterior on the A40:
  value and gradient 3.2e6 per second at 1,000 chains and 5.3e6 at 100,000, against 3.1e5
  and 7.8e5 in double precision (7 to 10 times). This is a rate only: with everything in
  single precision the likelihood returned NaN, so a mixed-precision likelihood (S4) has to
  be built before any accuracy claim. After the fixes the 41.9 s of run Q splits as HMC
  20.6 s, flow fit 11.3 s, flow jumps 9.1 s, so single precision alone can remove at most
  about 18 s; the flow fit and the jumps (about 9 ms per jump step) need their own work.
- **2026-12-22.** Correction to the profile above. Every sampler run built a new flow
  object, and flowjax stores new function objects in each, so the jump block was recompiled
  on each run (6.7 s) and the training step too (about 1.3 s). That compile sat inside the
  second, supposedly compile-free, repeat of every earlier timing in this log. Of the
  "flow jumps 9.0 s", about 6.7 s was compilation; the jump block itself costs 0.014 s per
  call once the proposals of all 50 steps are evaluated in one batch. Fixed by reusing the
  non-array parts of the first flow of each architecture (`jaxpe/flows/interface.py`).
- **2026-12-22.** Mixed-precision relative-binning likelihood, in the benchmark driver
  only. The waveform at zero coalescence time is evaluated in single precision and scaled
  by 1e22 (squares of 1e-22 underflow single precision, the cause of the earlier NaN);
  antenna factors and arrival times are double-precision scalars; the time phase uses the
  arrival time minus the fiducial one; per-bin products are single, sums over bins double.
  IMRPhenomD needed two table lookups changed so that single-precision inputs are not
  promoted. Against the double-precision binned likelihood on 2,000 posterior samples:
  mean 0.0000, standard deviation 0.006, largest 0.063 in ln L (the binning error itself is
  0.03). Gradient rate 1.3e6 per second at 1,000 chains and 4.3e6 at 10,000, against 3.1e5
  and 7.3e5. Second derivatives through the single-precision waveform are not finite, so
  the Hessian for the start still comes from the double-precision likelihood.
- **2026-12-22.** Single-precision flow (`GlobalLocalConfig.flow_dtype="float32"`):
  sampling and density evaluation of 50,000 points 32 ms to 5.5 ms each, a fit of 384
  steps 2.2 s to 1.2 s, held-out log-density unchanged (-14.36 against -14.37).
- **2026-12-22.** Run Q with all of the above (1,000 chains, 35 loops, 7.0e6 gradient
  calls, one A40, second repeat): 9.6 to 9.9 s over three seeds, 3.3 to 3.8 mbit against the
  reference, R-hat 1.07 to 1.08, jump acceptance 46 to 48%, importance-weight efficiency
  to the dense likelihood 99.9%. Split: HMC 3.4 s, flow fits 5.2 s, jumps 0.3 s, other
  0.9 s. With the flow in double precision: 15.4 s, 3.6 mbit. The start of this work was
  53.5 s. A fresh process still pays about 60 s of compilation, and the start point and
  binning reference still come from an earlier run, not from the data. With 4,000 chains
  and 5 steps per loop the time is the same (9.5 s) but R-hat is 1.9 in both
  mixed-precision runs (1.08 in double precision); the cause is not yet identified, so
  that setting is not recommended.
- **2026-12-22.** User direction: do not tune on the high-mass binary alone; test settings
  on a low-mass system in parallel, preferably one with `gwsl` paper results. The `gwsl`
  ladder has GW170817 with IMRPhenomD_NRTidalv2 (three detectors, 128 s, 23 to 2048 Hz, sky
  fixed, 10 sampled parameters; reference rung 884 s, fastest rung 1.36 s on an RTX 4500
  Ada). jaxpe had no tidal model, so `IMRPhenomD_NRTidalv2` was added (ported from ripple,
  MIT). Against LALSimulation over 8 random systems: one minus overlap below 1e-8,
  amplitude within 1e-6, identical taper cut-off; phase residual about 5e-4 rad, the level
  of the existing IMRPhenomD, with one case at 2.8e-3 rad not yet explained.
- **2026-12-22.** While the GW170817 data were fetched, two simulated events in Gaussian
  noise from the GW150914 spectra (SNR 20, reference point = injected truth, so not
  data-derived; comparison against a long run of the same sampler, whose own seed-to-seed
  difference is 2.0 to 2.5 mbit). Run Q settings, mixed precision:
  neutron-star binary (256 s, 224,257 frequencies, 62 bins): 9.1 s, 1.8 mbit, R-hat 1.09,
  efficiency to the dense likelihood 99.94%. Low-mass black-hole binary (chirp mass 8.9,
  8 s): 10.5 mbit, R-hat 1.25 with one stray chain; 35 loops are not enough there.
  50 loops: 3.6 mbit (17 s); 70 loops: 2.6 mbit (26 s); wider start (inflate 3): 6.2 mbit;
  20 training loops instead of 10: 5.5 mbit; 20 leapfrog steps with half the HMC steps:
  16.7 mbit. So the loop count that suffices depends on the signal, and a fixed count
  tuned on GW150914 does not transfer; a convergence-based stopping rule is needed (new
  task A1g).
- **2026-12-22.** Stray chains. The R-hat of 1.9 with 4,000 chains on GW150914 was one
  chain sitting at the distance prior edge (9,999 Mpc, ln L 25 against 290) for the whole
  run; the same kind of chain appears about once per 1,000 on the low-mass black-hole
  event. Neither HMC nor the flow jumps bring such a chain back. Added the opt-in
  `GlobalLocalConfig.reseed_below`, which moves such chains onto other chains during
  adaptation only; not yet measured in a run. Also found: a reference point with a spin of
  exactly zero makes the Hessian of the aligned-spin prior infinite, so `laplace_init`
  fails there.
- **2026-12-23.** GW170817 set up for the comparison with `gwsl`: strain and spectra
  downloaded with its catalogue tool (checksums equal those recorded in the published
  results), frequency-domain data exported (259,201 frequencies per detector), driver
  extended for three detectors, fixed sky and tidal parameters. Section "The `gwsl`
  neutron-star ladder against jaxpe" added. Not yet done: likelihood parity at the
  published samples and the first sampler run; both wait on the cluster, where the two GPUs
  and the CPU partition are taken by other jobs of the same account.
- **2026-12-23.** GW170817 against `gwsl` (all sampler runs on 16 CPU cores, double precision,
  because both GPUs were busy; no timings). Likelihood parity at 256 published posterior
  samples: jaxpe dense minus `gwsl` stored ln L mean +0.0001, std 0.0016; log prior equal to
  rounding. Relative binning with 63 bins against dense on the run's own samples: std 0.07 to
  0.08 in ln L, efficiency 99.5 to 99.6% (`gwsl` uses 564 bins). `gwsl` seed 1 against seed 2:
  up to 7.6 mbit.
  Run Q settings (35 loops): every parameter within 14 mbit except mass ratio at 84 mbit;
  50 loops: 46 mbit. Cause: the posterior has finite density at q = 1 (`gwsl` 95% point 0.986,
  ours 0.937); the interval map sends q = 1 to infinity and the Hessian mass matrix, aligned
  with the degeneracy at the reference point, makes that direction stiff, so chains do not
  reach q above 0.95.
  Trial fix in the driver (`--signed-q`): sample delta = (m_a - m_b)/(m_a + m_b) with fixed
  body labels, so equal mass is an interior point; for delta below zero the spins and tidal
  parameters are swapped. GW170817: 16.8 mbit at 35 loops, 7.1 mbit at 50 loops (R-hat 1.06),
  the `gwsl` seed-noise level. GW150914: no change (7.6 against 7.5 mbit, one seed each).
  Simulated low-mass black-hole binary (q about 0.63, away from 1): worse at 35 loops
  (31.7 against 14.9 mbit), as expected since the folded space then has two mirror modes.
  So the coordinate helps when the posterior reaches equal mass and hurts when it does not;
  not a default yet.
- **2026-12-23.** Flow training: steps grouped 16 per compiled call (`lax.scan`), losses
  identical to one call per step. Not measurable on CPU (arithmetic dominates there);
  kept out of the branch until timed on the GPU.
- **2026-12-24.** First GW170817 timings on one A40 (1,000 chains, signed mass difference,
  compile-free second repeat; `gwsl` rung 12 on an RTX 4500 Ada: 1.2 s, rung 3: 63 s).
  50 loops, mixed precision, single-precision flow: 15.4 s, 8.7 mbit, R-hat 1.05; split HMC
  5.1 s, flow fits 8.9 s, jumps 0.45 s, other 0.9 s. 35 loops: 9.2 s, 11.5 mbit, R-hat 1.09.
  50 loops in double precision: 56.7 s, 6.1 mbit (HMC 35 s). Binned against dense on the
  samples: std 0.08 to 0.09 in ln L, efficiency 99.4 to 99.5% in all three. A fresh process
  adds about 55 s of compilation.
  Three CPU seeds of the 50-loop double-precision run: 7.1, 16.4, 11.4 mbit, always in mass
  ratio and always toward equal mass (median 0.878 to 0.891 against 0.859 and 0.867 for the
  two `gwsl` seeds). So the result is not yet at the reference's seed noise (7.6 mbit); a
  100-loop run is in progress to tell slow convergence from a bias of the coordinate.
- **2026-12-24.** `fit_flow` with 16 steps per compiled call: 2.96 to 2.33 ms per step on the
  A40 (single precision), identical losses; adopted. Flow fits are now the largest share of
  the neutron-star run (58%); a sweep of flow depth, batch size and epochs on GW170817 and
  GW150914 is queued.
- **2026-12-24.** GW170817, 100 loops with the signed mass difference (CPU, double): 5.6 mbit
  at worst, mass ratio 3.3 mbit, R-hat 1.02. The coordinate is therefore unbiased; the
  mass-ratio residual of the 50-loop runs is unfinished convergence.
- **2026-12-24.** Flow-training cost, one seed each, mixed precision, A40 (time, worst
  divergence from `gwsl`, R-hat). GW170817, 50 loops: default flow (8 layers, batch 1,024)
  15.3 s, 7.3 mbit, 1.06; 4 layers 11.6 s, 7.6, 1.03; batch 4,096 with learning rate 3e-3
  9.7 s, 7.7, 1.08; 4 epochs 10.7 s, 9.5, 1.06; 4 layers with batch 4,096 8.35 s, 8.4, 1.06.
  GW150914, 35 loops: 9.0 s, 3.4 mbit, 1.07; 6.9 s, 4.6, 1.10; 6.0 s, 4.5, 1.11; 6.6 s, 3.4,
  1.13; 5.3 s, 4.3, 1.12. With 4 layers and batch 4,096 the fits cost 2.0 s and 0.9 s and HMC
  (5.1 s, 3.4 s) is the largest share again. Differences in divergence are within seed
  noise; seeds 2 and 3 of the default and the cheapest setting are queued before adopting.
- **2026-12-24.** Seeds 2 and 3 of the flow-training comparison (worst divergence from `gwsl`
  over seeds 1, 2, 3). GW170817, 50 loops: default flow 7.3, 10.7, 9.0 mbit in 15.3 s;
  4 layers with batch 4,096: 8.4, 16.3, 15.4 mbit in 8.5 s. GW150914, 35 loops: default 3.4,
  4.2, 3.7 mbit in 9.0 s; cheap 4.3, 4.1, 7.8 mbit in 5.4 s. The cheap flow is faster but
  less accurate at equal loop count, so it is not adopted; the single-seed sweep had hidden
  this. Open: whether the cheap flow with more loops beats the default at equal time.

