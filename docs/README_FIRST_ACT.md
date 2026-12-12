# ECM 2027 · Simulation Round · Policy submission (attempt 2 candidate) + Data Rx evidence

**Team ID `ECM-327` · Team name `GUYUE` · independent participant (no institutional affiliation)**

Read this file first. **This package is a replacement candidate for attempt 1**, not an addition:
attempt 1 shipped a zero-training replay of one demonstration; this one ships the organizers' own
ACT baseline (`checkpoint-40000`) wrapped in a policy server that actually reads observations.
If more than one file was accepted for the same attempt, use **this** one — it is the same policy
plus the two corrections described in §2.1 and §2.2, and it is a strict superset in behaviour.

**We do not claim a score.** Nothing here has been run on the official simulator; we have no GPU
and no Isaac Sim. What is claimed is narrower and checkable: the container starts, speaks the
`ecm27.policy.v1.Policy` contract, emits legal 19-dim actions, and finishes a 45,000-step episode
well inside the 300-minute wall clock **on CPU alone**.

---

## 1. What changed and why

Attempt 1 replays one real demonstration with the base channels held at zero. It cannot work when
the base is randomised, and that is measurable rather than rhetorical:

- All 227 newly downloaded demonstrations start from **exactly** `(0.40, −0.85, 90°)` — standard
  deviation 0.0 on all three. The evaluator resamples ±0.10 m and ±0.1745 rad every episode.
- With the base displaced, replay misses the true reachable pose by a median of **1.07 m**
  (p90 1.34 m). Rigid first-frame alignment recovers 1–13 % of path RMSE; the grasp point is still
  off by a median **16.35 cm**, and the share of pairs within 2 cm is **0 %**.
- Estimated per-episode hit rate ≈ **0.25 %**; probability of at least one hit in 20 episodes ≈ 4.9 %.

An observation-driven policy attacks exactly that failure. So this package runs the official ACT
checkpoint, which sees the three cameras and the 77-dim joint vector — plus two corrections around
it, both derived from the organizers' own files rather than from guesswork: the first-frame base
offset (§2.1) and the pinned base channels (§2.2).

## 2. What the policy is

`policy/act_policy.py` is a client: it calls `GetObservation` / `Step` on `ECM27_EVAL_ENDPOINT`,
exactly like attempt 1. Weights are baked into the image; nothing is downloaded at runtime.

| Item | Value |
| --- | --- |
| Checkpoint | `sgeaichallenge/ecm27_sim_track` → `checkpoint-40000/pretrained_model` |
| sha256 (model.safetensors) | `065552ca4c31e9c11bb21e9894087d65c29067a784959dcdc76d1d060bd35af2` |
| Chunk / reuse | chunk 100, reuse **10** (`ECM27_ACT_REUSE`, 1 = every step) |
| Action dim | model 20 (legacy) → **19** by the evaluator's own wheel formula (see §2.3) |
| Gripper | passes through as ±1 (negative = closed), as in the training data |
| Base-pose compensation | on by default; `ECM27_BASE_FIX=0` disables — see §2.1 |
| Base (chassis) channels | **pinned to zero** by default; `ECM27_BASE_PIN=0` disables — see §2.2 |

### 2.1 The one thing we added around the checkpoint

The evaluator resamples the base every episode (`ROBOT_RESET_POS_DEV_X/Y = 0.10` m,
`ROBOT_RESET_YAW_DEV = 0.1745` rad), while actions are **absolute end-effector poses in the root
frame**. A displaced base therefore shifts the entire action stream in world coordinates by up to
~15 cm (10 cm translation, plus `|p|·δ ≈ 0.10` m of rotation), and the policy cannot correct it from
inside the root frame: its state is three cameras plus 77 joint values, **the base pose is not in it**.

It is recoverable from the first frame, because `eef_pos` is in world axes relative to the
environment origin. Two ends of a rigid body give the offset directly: register the first frame's two
`eef_pos` points against the anchor template (left `(0.1010, −0.5007)`, right `(0.6990, −0.5007)`,
measured over 227 demos with zero spread) to get `(d, dθ)`, then map actions back through
`p = Rz(−dθ)·(p* − R₀⁻¹d)`, with pose and base velocity left-multiplied by `Rz(−dθ)` and the grippers
untouched.

This is not an assumption about the API — it is measured on the organizers' own files. Fitting the
root-frame `obs/raw_action/lpose_abs` against world-frame `obs/eef_pos` over all 227 demonstrations
returns base yaw **+90.000°**, base xy **(0.4000, −0.8500)** and a registration residual of
**0.000 mm**, i.e. `W = R(θ₀)·p_root + t₀` holds exactly.

Verification (`base_fix_realdirect_probe.py`, 227 real demonstrations):

| Check | Result |
| --- | --- |
| Back-solve on the 227 real first frames | all `d = 0.000 mm`, `θ = 0.00000°`; worst residual **0.0169 mm** — no false positives |
| 454 injected shifts (±0.10 m / ±10°) | displacement error max **0.0266 mm**, angle error max **5.7e-6°**, zero rejections |
| Runtime with / without compensation at the anchor | max output difference **0.0** (bit-identical) |

The last row is the point: **when the base sits on the anchor, this code changes nothing**, and any
frame failing the gate (residual >20 mm, `|d|` >0.15 m, `|θ|` >0.20 rad) is passed through untouched.
It can only act when a displacement is actually measurable, and then it acts on geometry alone.

### 2.2 The second thing: the base channels are pinned

The checkpoint's last three action channels (`16:19` → `vx, vy, wz`) are severely out of distribution
with respect to the data it was fitted on, and the evaluator applies them **directly**: the action
term calls `write_root_velocity_to_sim`, so a commanded velocity is integrated over the episode
rather than resisted by wheel friction.

| Measured | Value |
| --- | --- |
| 227 successful demos (1,290,046 steps): base speed | max **0.010 m/s**, mean 0.00058; net drift over a demo, median **2.7 cm**, max 4.8 cm |
| Same checkpoint replayed on one real demo episode (7,030 steps) | `vx` max **0.286**, `vy` max **0.755**, `wz` max **0.710**; integrated at 0.02 s → **3.13 m** net translation, **2.44 rad** net yaw, 11.2 m of path |

Every successful demonstration performs the whole chamber task with a static base — the arm reaches
the chamber, the lid and the wipe surfaces without repositioning. So the correct value of these three
channels is zero, and the checkpoint's own output would drive the robot metres away from the table.
We therefore zero them by default (`ECM27_BASE_PIN=0` restores the raw output; the console line and
`timing()` report `base_pin` either way).

A second benefit falls out of it: with the base no longer moving after the first frame, §2.1's
offset estimate stays valid for the whole episode instead of for a few seconds.

This is not only our reading of the code. In the public tracker the organizers confirmed it on
2026-12-08: issue #3 ("how will the base command in `actions[16:20]` be executed?") was closed with
*"Fixed — actions now drive base velocity directly"*, and issue #5 got *"base velocity is executed"*.
The same comment also confirms the reset pose is `(0.40, −0.85) ± 10 cm` — the numbers §2.1 measures
against.

### 2.3 A documentation trap we had to resolve: the wheel formula

The README converts the 20-dim legacy action with

```
vx=(w1+w2+w3+w4)/4   vy=(-w1+w2-w3+w4)/4   wz=(-w1+w2+w3-w4)/4
```

but the code that actually executes, `robofinals/distributed/grpc_policy.py` (the 20-dim branch),
uses

```
vx=(w1+w2+w3+w4)/4   vy=(-w1+w2+w3-w4)/4   wz=(-w1+w2-w3+w4)/4
```

i.e. the README's lateral and yaw lines are **swapped**. The code is right: it is the exact inverse
of `GalbotBaseVelocityAction`'s `wheel_vel = (vx−vy−wz, vx+vy+wz, vx+vy−wz, vx−vy+wz)`. We follow the
code — §2.1's `wheels_to_base` is tested against that composition for four (vx, vy, wz) triples — and
because §2.2 pins the base, the difference is inert in the submitted configuration either way.

## 3. Measured here (CPU, no simulator)

Real demonstration frames, cold-start single step:

| Metric | Value |
| --- | --- |
| Forward pass, batch 1 (incl. 480×640 → 224 resize) | median **298 ms** (p90 445) |
| 45,000 steps at reuse 10 | **22.3 min** — limit is 300 min |
| Non-finite actions | 0 |
| Channel-group MAE vs ground-truth actions | left pos 0.0114 m · right pos 0.0363 m · grippers 0.0313 · left rot 0.0125 · right rot 0.0458 |

For comparison, the attempt-1 replay on the same observations scores 0.087 / 0.096 / 0.270 on
left pos / right pos / grippers — i.e. ACT is 2–8× closer to the recorded actions. That is a
**fidelity** statement about the checkpoint, **not** a task score.

## 4. Two ways to run it (either is sufficient)

**A. Registry reference**

```
ghcr.io/guyuezheng33-ai/ecm327-policy-act@sha256:01ba0b3a20d1324f245bf87eea0c15de1b01da79a389ecf4ca69fea04b02ce3c
```

Anonymous pull verified against the registry index (`linux/amd64` → `sha256:9afc3d66…7cf1c0`),
built by CI from commit `9ce4625` (workflow run 48840542644, green, container smoke included). The
`app/policy/act_policy.py` inside that image was read back out of the registry layer (19,347 chars,
`base_pin` ×7, `_hold` ×3) and is the same file as in this archive. Pin the digest, not `:act` (or a
per-run tag). The earlier ACT images `sha256:c02d25ce…53706b20` (`:6`, no wheel-formula fix),
`sha256:fad3ca92…1a67c` (`:4`, base-pose compensation only) and `sha256:0101487e…606844194` (`:3`)
stay pullable, as does the attempt-1 replay image
(`ghcr.io/guyuezheng33-ai/ecm327-policy@sha256:5cd45f73…428daea`), if the organizers want to compare.

**B. Build from source in this package**

In the submitted archive, `Dockerfile` and `Dockerfile.act` are byte-identical and both build **this**
policy, so the archive behaves the same whichever name a pipeline picks; the attempt-1 replay image
is a separate deliverable with its own digest above.

```bash
# weights are not in this zip (197 MB); fetch them where the build has network
python -m pip install huggingface_hub
huggingface-cli download sgeaichallenge/ecm27_sim_track \
  --include "checkpoint-40000/pretrained_model/*" --local-dir /tmp/ckpt_src
mkdir -p act_ckpt && cp -r /tmp/ckpt_src/checkpoint-40000/pretrained_model/. act_ckpt/

docker buildx build --platform linux/amd64 -f Dockerfile.act -t ecm27-policy-act:latest .
docker run --rm --network <evaluator-network> -e ECM27_EVAL_ENDPOINT=<host:port> ecm27-policy-act:latest
```

## 5. Runtime requirements

| Item | Value |
| --- | --- |
| Architecture | `linux/amd64` |
| CPU | 4 vCPU recommended (`OMP_NUM_THREADS=4`); 1 vCPU still finishes, ~4× slower |
| Memory | ~1.2 GB RSS (torch CPU + 197 MB weights) |
| GPU | **none required** |
| Network | outbound to `ECM27_EVAL_ENDPOINT` only |
| Wall clock | 22.3 min per 45,000-step episode at reuse 10 on 4 vCPU |

## 6. What we verified before packaging

- `policy/smoke_local.py --entry policy/act_policy.py`: mock server on the real proto, 19-dim,
  no NaN, no out-of-range values, one forward per 10 steps → **PASS**.
- `policy/act_selfcheck.py`: real frames, latency and per-channel MAE as in §3.
- `pytest tests`: 56 pass in the repository (26 of them ACT-specific, including 8 for the base-pose
  compensation, 3 for the base pin, 4 for the wheel-formula inverse and 2 for the failure-path holds);
  the archive ships 51, because five exercise the offline pick_demo helper),
  ruff clean.
- Attempt-1 replay path re-run after the shared `smoke_local.py` edit: still **PASS**.
- Failure paths are tested too, because a crash costs an episode: a forward pass that raises or
  returns non-finite values holds the last commanded row (emitting zeros would aim both arms at the
  robot's own base), and a `Step` that fails for any reason other than `FAILED_PRECONDITION` re-reads
  observations instead of re-sending the action.

## 7. Boundaries, stated up front

- The checkpoint was trained on demonstrations whose base never moves (std 0). The evaluator
  randomises the base ±10 cm / ±10°. §2.1 realigns the **geometry** of that shift, but it cannot fix
  the other half of the problem: the cameras also see a different viewpoint, and nothing here was
  tested in simulation. **This is a distribution shift we cannot evaluate**, so a low score is a
  live possibility; a crash or an illegal action is not, within what we could measure.
- No fine-tuning. With no GPU and no simulator, "we improved the weights" would be unverifiable,
  so it was not attempted.
- The base channels are zeroed by default (§2.2). The justification is 227/227 successful demos,
  not a simulation result; it is a correction back to the demonstrated distribution, not a policy
  improvement.
- No `delta_*` numbers appear anywhere in this package. The Data Rx ledger's calibration
  statistics remain `null` — nothing has been settled, and writing `0` would be a fake measurement.

## 8. The Data Rx bundle (unchanged from attempt 1)

`docs/rx_card.md` / `docs/rx_card.json` — 166 picked / 190 dropped of 373, 15 of 77 observation
dimensions actually moving, expected gain `null` (`unverified: no_ab_result`), selection rule
`coverage_v2` (batch-stratified farthest-point sampling, deterministic). `docs/result.md` and
`docs/result_v2.md` are the negative result and its fix: v1 "cheapest frames first" was **+8.9 %**
worse than full data and was replaced; v2 costs **4.5 %** against full data but beats a random
subset by 5.0–13.0 % in every fold. Verdict recorded as **partial**, not as success.

