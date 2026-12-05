# Data Rx — a prescription card for embodied-AI training budgets, built on ECM 2027

**Team ECM-327 (GUYUE), independent participant.** Contest deliverable: the policy image, plus the
gate, the prescription card and the evidence bundle it was validated with.

## What we actually claim

Not a score. We claim four checkable things:

1. A submission image that speaks the official contract and can be pulled anonymously.
2. A gate that, given a dataset, answers **"what can this data support and what can it not"**
   with a per-layer verdict — and refuses to answer where the answer is not identifiable.
3. A **prescription card**: with a fixed budget (30 GPU-hours, 12 ms/frame), which 166 of 373
   episodes to spend it on, which of 77 observation dimensions actually move, and what the expected
   gain is — `null`, because it has not been measured yet.
4. That the selection rule inside that card was **falsified by our own experiment and replaced**,
   and that both the negative result and its fix are shipped rather than quietly patched.

## The submission

`ghcr.io/guyuezheng33-ai/ecm327-policy`, `linux/amd64`, 9 layers, anonymous pull verified.
Zero training, numpy only, no network at runtime. The policy replays **one real demonstration** —
the one closest to the mean of the 373-episode pool — at the official 0.02 s control step
(6192 steps, 123.8 s). Base channels are zeroed: the demonstrations disagree on wheel direction,
and averaging them integrates to +4.10 m of lateral drift.

Why a single demonstration and not the average: the grippers are 0/1 commands and each
demonstration grasps at a different moment, so the mean smears the hand into something that barely
moves — mean-abs step **0.0030** over the 16 pose channels with **2** gripper transitions, against
**0.0145** and **8** (four open/close cycles, matching the six subtasks' grasp count) for the
chosen one. A trajectory nobody performed cannot be expected to reach milestones; one that somebody
did is at least a coherent attempt. Structurally argued, not measured: no simulator here.

## The card: three answers, one page, five hashes

`rx_card.json` / `rx_card.md`. The back of the card carries the sha256 of every input, so the card
can be recomputed rather than trusted:

| Question | Answer |
| --- | --- |
| ① Which episodes | 166 picked / 190 dropped of 373, rule `coverage_v2` |
| ② Which dimensions | 77 dims, **15 moving**, 62 constant — training the constant ones buys nothing |
| ③ Expected gain | `null`, `unverified: ["no_ab_result"]` — no evaluation yet |
| ④ On what evidence | `fleet.json`, `episode_desc.json`, `jointloss.json`, `policycheck.json`, `milestones.json` |

## The falsification: v1 was wrong, v2 is only partly right

A CPU proxy of the budget question — same 120,000 training rows per arm, ridge regression
`action ~ state`, 20 % of instances held out, five seeds. Thresholds were frozen in
`PROTOCOL_PROXY.md` **before** the first run; a second protocol, `PROTOCOL_PROXY_V2.md`, records
that v2 was registered *after* seeing v1 and explicitly does not revise v1's verdict.

| Arm | Normalised error ↓ | Reading |
| --- | --- | --- |
| A · all 298 training episodes | 0.5837 | reference |
| B · v1 "cheapest frames first" | 0.6359 | **+8.9 %**, 2/5 folds breach the 10 % gate → *not established* |
| B · v2 coverage sampling | 0.6100 | **+4.5 %**, 1/5 folds "holds", 4/5 "partial" |
| C · random subset, same budget | 0.6740 | v2 beats it by 5.0–13.0 % in every fold |

So the first rule — "cheap episodes first" — is dead. The replacement is batch-stratified
farthest-point sampling over a per-episode descriptor (mean/std of `state` and `action`, plus log
frames), deterministic, and it beats random selection in every fold. But it still costs about
**4.5 % fit for 43 % fewer episodes**. We report that instead of rounding it to "no loss": the
number a lab needs is the cost, not the direction.

## The ledger: commit first, measure later

Append-only. The card was registered as `cca2ea035eef` while `delta` could still be `null`; four
predecessor cards are `void` with written reasons (a selection-rule change; a byte-level change from
code restructuring; a rename of the project directory; and finally stripping absolute paths out of
the evidence so the same submission hashes the same on any machine). Numbers, picked set, budget and
`delta_*` never changed in any of the four. Settlement requires a timestamp
later than registration; re-settling is refused. Until a real evaluation exists, `calibration.json`
reports `bias / coverage / hit_rate` as **`null`, not `0`** — a zero would be indistinguishable
from a measured zero, which is the failure mode the ledger exists to prevent.

## The gate: twelve layers, three kinds of answer

Each layer is a subcommand writing JSON; `edmg dossier` folds them into one offline HTML page with
a sha256 manifest, and `edmg dossier --verify` recomputes it (13 files, `bad=0`).

*Usable* (9): container/metadata, per-frame parquet reads, a fault-injection self-test that measures
the gate's own sensitivity, pixel decoding, reset-contract compliance (6/6 against the official
anchor), conversion fidelity (per-value diff 0, 4424 B/frame lost), target-field value, closed-loop
feasibility, claim-level receipt.
*Not identifiable* (3): milestone observability (13 points / 6 stages, 0 labels in the mirror,
0/13 self-computable), cross-batch comparability (needs repetitions), and the dataset card's own
claims (`violated`).

## Three places the gate was wrong on real data

**1. A criterion that only worked on synthetic data.** The first "can `action` + `state` reconstruct
`joint_targets`?" test used linear regression with a temporal hold-out: R² = 0.94 on synthetic data,
**R² = −8e4** (worst −8.7e6) on 24 real episodes. The target is a controller-integrated absolute, so
it drifts outside any training window, and the pooled R² was diluted by 62 static dimensions.
Replaced with three criteria that need no extrapolation — block redundancy (308 = 4×77, spread
4.1 % of travel), active dimensions (15 of 77 move), per-joint offset model (R² median 0.9637,
residual 0.111 rad = 3.0 % of travel). Verdict reversed: the mirror did **not** lose supervision,
only the absolute datum.

**2. A documentation claim that does not hold.** The dataset card says the observation state is
constant per episode; 70/70 mirror episodes disagree. The gate reports `violated` and states what
that does and does not mean.

**3. An upgrade designed, then rejected on measurement.** Proportional tracking
(`command = reference + gain·(reference − measured)`) needs observations and actions in one frame.
On 24 episodes they are not: translation differs by a median **1.556 m** (1.228–1.724), best
quaternion-derived rotation error **1.27** across {wxyz, xyzw} × {R, Rᵀ}, **0/24** qualify. The gain
ships at **0**, stays behind a flag, is pinned by a unit test and asserted at image build time.

## Reproduce

```bash
python -m ruff check policy tests && python -m pytest tests -q      # 28 tests
python policy/smoke_local.py --envs 9 --steps 40                    # fake evaluator, no CUDA
python policy/pick_demo.py                                          # rebuild the shipped trajectory
```

Gate side (contest bundle): `scripts/regen_all.ps1` re-derives every published number in 131–233 s
and ends on `dossier --verify` (13 files, `bad=0`); three consecutive runs produce byte-identical
`artifacts/**/*.json`. Each layer verdict is one row of `CLAIMS.csv` (claim → evidence file →
sha256 prefix → recompute command), and `scripts/check_ledger.py` fails the build if a row claims a
verdict without evidence.

## Limits we will not paper over

No CUDA, Docker or WSL on the authoring machine, so the official `roco` simulator never ran here:
every policy-side number is local replay, not evaluation, and the A/B/C experiment is a CPU proxy,
not the official protocol — `delta_*` stays `null` until a real receipt exists. 24 of 227 batch-2
source files were examined, not 900 episodes. The scoring points cannot be self-computed without
labels. Nothing here says the card improves a trained policy's score; it says which data to spend a
fixed budget on, and what that choice costs in fit.
