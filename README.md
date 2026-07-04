# A Backend-Agnostic MWIS Kernel for Green Hydrogen Unit Commitment, with Neutral-Atom Hardware Validation

Code release accompanying the paper of the same name. This repository
contains the classical pipeline and the hardware-adapted 2-row folding
embedding used in the 15-day QuEra Aquila rolling validation campaign
described in the paper. The paper itself and the raw hardware-campaign
result data are distributed separately and are not part of this code
release (see "Repository layout" below).

## What this is

Green hydrogen production via electrolysis couples a classically hard Unit
Commitment (UC) scheduling problem with a combinatorially rich space of
feasible schedule perturbations. This repo implements a **backend-agnostic
combinatorial move-WMIS kernel**: it compiles a UC dispatch problem into a
weighted conflict graph over schedule perturbations ("moves"), decoupled from
any specific solver backend. The same graph has been validated on two
qualitatively different backends without changing the kernel logic:

1. **Exact classical solve** — HiGHS branch-and-bound MILP (`scipy.optimize.milp`), an exact upper bound.
2. **Neutral-atom hardware** — QuEra Aquila via AWS Braket, using a 2-row FOV-folding embedding and a 4-phase post-processing pipeline.

A classical simulated-annealing (SA) local-refinement stage, seeded from
whichever backend ran, sits downstream of both and is common to every
backend. See the paper, §2, for the full architecture description and its
supplementary information for additional data (full 11-strategy AHS
parameter sweep, per-day hardware statistics).

**No quantum advantage is claimed.** The AHS+SA hybrid pipeline is not faster
than the classical exact solver; the empirical finding is that it produces LP
dispatch margins that are functionally equivalent to (and on a subset of days,
marginally better than) the exact classical baseline across all 15 rolling
campaign days — evidence that a noisy NISQ-era processor can be a *usable*
component in a real dispatch pipeline, which is a different and more modest
claim than a speed or quality advantage.

## Repository layout

```
scripts/
  mwis/                         MWIS graph construction + classical exact/greedy baselines
  geometric_kernel/             naive (non-folded) geometric embedding
  quantum_kernel/                the move-WMIS kernel: move generation, LP-dual scoring,
                                 diversity pruning, SA refinement, AHS solving + post-processing,
                                 2-row folding embedding, N-scaling sweep driver
  quantum/                      legacy AHS zig-zag encoding helper (used by an earlier
                                 exploratory AHS sampler; retained for provenance)
  unified_field/                shared move/excitation-field bridge layer used by the kernel
  results/                      not included in this code release; driver scripts write
                                 their output here when run
  tests/, quantum_kernel/tests/ pytest suite covering the modules above
q100_green_h2_commitment_v1/    the underlying UC/LP model (`quantum_energy` package):
                                 100-scenario stochastic dispatch LP, price/scenario/wind
                                 data, equipment parameters
```

This layout, including the `q100_green_h2_commitment_v1` folder name, mirrors
the internal project structure exactly (several modules use hardcoded
relative paths into it). It is *not* a separate historical project — it is
the LP/dispatch model layer that the combinatorial kernel sits on top of.

The paper (`main.md`, Chinese translation `main_zh.md`, supplementary
information, figures and their generation scripts) is distributed
separately from this code repository and is not present in a fresh clone.

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e q100_green_h2_commitment_v1/   # installs the `quantum_energy` package
```

Run everything with the repo root on `PYTHONPATH` (or rely on the editable
install above plus running from the repo root):

```bash
export PYTHONPATH=".:q100_green_h2_commitment_v1/src"
```

## Running the tests

```bash
pytest scripts/tests/ scripts/quantum_kernel/tests/ -q --continue-on-collection-errors
```

797 tests collect: 732 pass, 25 fail, 40 skip. One further test module,
`test_mode_b_rolling.py`, fails to collect entirely (loads its fixture data
at import time) and its tests are not part of the 797 above; without
`--continue-on-collection-errors` a plain `pytest` invocation aborts before
running anything. None of this is introduced by this release's code changes
— it splits into two causes, kept visible rather than quietly dropped:

**Pre-existing in the source project (15 failures):**

- `test_ahs_mwis_solver.py` (4) and `test_quantum_kernel.py::AHSAdapterPreflightTest`
  (4) and `test_ahs_adapter.py::test_ahs_preflight_blocked_budget_exceeded` (1) —
  assertion strings drifted from the current `ahs_adapter.py` messages/defaults.
- `test_budget_reconciliation.py::test_prior_spend_matches_cumulative` (1) —
  compares a per-wave AWS spend snapshot against a cumulative total that was
  not updated after the final N-scaling run; both source files are
  hardware-campaign bookkeeping and are not included in this code release.
- `test_effective_kernel.py` (2) and `test_resource_response.py` (2) — these
  two files call `setup_case_for_day()`, which mutates the shared
  `q100_green_h2_commitment_v1/data/q192/*.csv` files in place; run in
  isolation they pass, but interleaved with other tests that mutate the same
  files in a different order they can fail. This is a pre-existing test
  isolation gap (tracked, not silently patched over).
- `test_day1_sanity.py::test_day1_lp_margins` — not a failure, just slow (a
  full 100-scenario stochastic LP repair takes on the order of minutes); it
  is excluded from CI-speed runs by convention, not by skip marker.

**Caused by this release's data exclusion (10 failures + 1 uncollectable
module):** `q100_green_h2_commitment_v1/data/` and
`.../april_quantum_handoff/` — price, scenario, and equipment-parameter
datasets, some third-party-sourced — are not included in this code release
(see "Repository layout"). Tests that read them directly fail; the one
module that loads its fixture data at import time instead of inside a test
function cannot be collected at all:

- `test_contracts.py` (2), `test_effective_kernel.py` (2 additional beyond
  the pre-existing ones above), `test_quantum_kernel.py::test_cli_writes_json_summary`
  (1), `test_resource_response.py::test_cli_writes_response_kernel_artifact`
  (1), `test_unified_field_grid.py` (4).
- `test_mode_b_rolling.py` — fails to collect (`FileNotFoundError` at import
  time in `rolling_utils.load_pi`).

Supplying your own copies of these CSVs in the layout expected by
`q100_green_h2_commitment_v1/src/quantum_energy` restores the full pass rate.

## Reproducing the paper's key results

The driver scripts below regenerate each result from scratch into
`scripts/.../results/` (gitignored, not part of this release). Pre-computed
result JSONs, the paper source, and the figure-generation scripts that read
them are part of the separate paper release. Hardware-campaign results in
particular are not bit-reproducible from a fresh run: AHS sampling is
stochastic, and reproducing them requires your own AWS/Braket access and
budget.

- **Classical warm-start / cold-start comparison (§3.1):**
  `scripts/quantum_kernel/warmstart_harness.py`.
- **Rolling-horizon dispatch feasibility (§3.1):**
  `scripts/quantum_kernel/mode_b_rolling.py` (the £23,622 margin figure
  cited in the paper).
- **AHS schedule parameter sweep (§2.3.1):**
  `scripts/quantum_kernel/ahs_ground_truth.py` (N=12 exact diagonalisation,
  11-strategy sweep; see the paper's supplementary information for the full
  table).
- **15-day rolling AHS hardware campaign (§3.2, Table 1/2):** per-day driver
  `scripts/quantum_kernel/mode_b_rolling.py`, reprocessed via
  `scripts/quantum_kernel/_reprocess_rolling_sa_lp_v2.py`.
- **N-scaling sweep N=50→144 (§3.2.5, Table 3):** driver
  `scripts/quantum_kernel/_run_n_scaling_sweep.py`, analysis
  `scripts/quantum_kernel/_analyze_n_scaling.py`.

Submitting new jobs to real Aquila hardware requires your own AWS account with
Braket access configured (`aws configure` / standard boto3 credential chain).
No AWS credentials or account identifiers are stored in this repository.

## What we learned (engineering notes)

This kernel went through three architecture pivots before arriving at the one
described in the paper:

1. A raw 192-variable commitment-bit QUBO had a trivial all-on ground state
   once electrolyser operating costs were correctly included in the linear
   bias — an internal modelling bug, not a property of QUBO formulations in
   general (see the paper, §1, for the corrected literature framing).
2. A direct King-graph MWIS encoding of commitment bits (rather than
   perturbations) could not be stitched back into a feasible full UC schedule
   by the classical repair layer — the kernel was too sparse to carry the
   hydrogen delivery contract and stochastic dispatch requirements.
3. The move/excitation formulation used throughout this repo: kernel
   variables represent schedule *edits* around a feasible reference schedule,
   not raw commitment state. This is what actually survives LP repair.

The 15-day hardware campaign additionally required three offline
post-processing fixes (LP margin never computed on the AHS path; SA
warm-start never wired to the AHS selection; negative-weight noise atoms not
pruned from the raw AHS objective) discovered and corrected entirely through
reprocessing of already-collected hardware shot data, at zero additional
hardware cost. The full write-up of that debugging process is intentionally
not part of the paper (it is a software engineering narrative, not a
scientific result), but the corrected pipeline and its evidence trail are
fully preserved here for anyone extending this work.

## Citation

If you use this code, please cite the paper (reference list in §6) and, for
the underlying solver, Huangfu and Hall, "Parallelizing the
dual revised simplex method," *Mathematical Programming Computation* 10(1),
119-142, 2018 (HiGHS).
