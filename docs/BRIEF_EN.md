# EDMG — an acceptance gate for embodied-AI datasets, built on ECM 2027

**Team ECM-327 (GUYUE), independent participant.** Contest deliverable: the code in this
repository plus the gate and evidence bundle it was validated with.

## What we actually claim

Not a score. We claim three checkable things:

1. A submission image that speaks the official contract and can be pulled anonymously.
2. A gate that, given a dataset, answers **"what can this data support and what can it not"**
   with a per-layer verdict — and refuses to answer where the answer is not identifiable.
3. That the gate has been wrong twice on real data, both times caught by its own checks,
   and that the corrections are visible in the repository rather than quietly patched.

## The submission (probe, 1 of 5 allowed)

`ghcr.io/guyuezheng33-ai/ecm327-policy`, `linux/amd64`, digest
`sha256:40736ca8…685d3f647`, 72.3 MB compressed, 9 layers, anonymous pull verified.
Zero training, numpy only, no internet at runtime: it replays a 900×19 mean action
trajectory over the official 0.02 s control step (7833 steps, 156.7 s), base channels
zeroed because averaging wheel commands across operators integrates to +4.10 m of drift.
Its purpose is to obtain the organizers' per-milestone report, which is the only external
label this task can produce.

## The gate: twelve layers, three kinds of answer

Each layer is a separate subcommand writing JSON; `edmg dossier` folds them into one
offline HTML page with a sha256 manifest, and `edmg dossier --verify` recomputes it.

Answers that are *usable* (9): container/metadata, per-frame parquet reads, a fault-injection
self-test that measures the gate's own sensitivity, pixel decoding, reset-contract compliance
(6/6 against the official anchor), conversion fidelity (per-value diff 0, 4424 B/frame lost),
target-field value, closed-loop feasibility, and a claim-level receipt.
Answers that are *not identifiable* (3): milestone observability (official 13 points / 6 stages,
0 labels in the mirror, 0/13 self-computable), cross-batch comparability (needs repetitions),
and the dataset card's own claims (violated).

## Three places we were wrong, and what it cost

**1. A criterion that only worked on synthetic data.** Our first "can `action` + `state`
reconstruct `joint_targets`?" test used linear regression with a temporal hold-out: R² = 0.94
on synthetic data, **R² = −8e4** (worst −8.7e6) on 24 real episodes. Diagnosis: the target is
a controller-integrated absolute, so it drifts outside any training window, and the pooled R²
denominator was diluted by 62 static dimensions. Replaced with three criteria that need no
extrapolation: block redundancy (308 = 4×77, block spread 4.1 % of travel), active dimensions
(15 of 77 move), and a per-joint offset model (R² median 0.9637, residual 0.111 rad = 3.0 % of
travel). Verdict reversed: the mirror did **not** lose supervision — only the absolute datum.

**2. A documentation claim that does not hold.** The dataset card says the observation state is
constant per episode; 70/70 mirror episodes disagree. The gate reports `violated` and says what
that does and does not mean (the sentence is false now; it is not evidence of bad intent).

**3. An upgrade we designed, then rejected on measurement.** The obvious improvement over blind
replay is proportional tracking, `command = reference + gain·(reference − measured)` using the
`eef_pos` / `eef_quat` the evaluator already sends. It requires observations and actions to share
a frame. On 24 episodes they do not: translation differs by a median **1.556 m** (1.228–1.724),
and the quaternion-derived rotation matches the same-frame pose block at best **1.27** error
across {wxyz, xyzw} × {R, Rᵀ}; **0/24** episodes qualify. A metre-level bias means the correction
pushes the arm the wrong way, so the gain ships at **0**, the code path stays behind an env flag,
a unit test pins the default, and the image build asserts it. Scope of the claim: this rejects
tracking *on this dataset*, not in the simulator, where observation and action may well be
co-derived.

## Reproduce

```bash
python -m pytest tests -q && python -m ruff check policy tests   # 25 tests
python policy/smoke_local.py --envs 9 --steps 40                 # fake evaluator, no CUDA
```

Gate side (the contest evidence bundle, not this repo): one command re-derives every published
number in **78 s** — `scripts/regen_all.ps1` runs framecheck → jointloss → resetcheck →
policycheck → dossier + claims ledger → `dossier --verify` (11 files, `bad=0`) → submission
self-check → ruff → 275 tests. Each of the twelve layer verdicts is also emitted as one row of
`CLAIMS.csv`: claim → evidence file → sha256 prefix → the command that recomputes it, and
`scripts/check_ledger.py` fails the build if any row claims a verdict without evidence.

```bash
python -m edmg framecheck --source <hdf5_root>                   # same-frame check; calibration runs too (1 cm offset must fire)
python -m edmg dossier --root artifacts --ledger CLAIMS.csv      # claim ledger
python -m edmg dossier --root artifacts --verify                 # hash-check the bundle
```

## Limits we will not paper over

No CUDA, Docker or WSL on the authoring machine, so the official `roco` simulator never ran here:
every policy-side number is local replay, not evaluation. 24 of 227 batch-2 source files were
examined, not 900 episodes. The 13 scoring points cannot be self-computed without labels. No real
evaluation receipt exists yet — it requires one submission, which is a manual step.

## What we would do with one more week and a GPU

Run the same frame check inside the simulator (the one measurement that could un-reject tracking),
then test whether a per-joint offset plus a single demonstration beats the mean trajectory — a
change the gate can score without needing the official rubric, because the metric is reproducible
from the released data.
