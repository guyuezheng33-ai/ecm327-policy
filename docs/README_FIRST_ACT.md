# ECM 2027 · Simulation Round · Policy submission (attempt 2 candidate) + Data Rx evidence

**Team ID `ECM-327` · Team name `GUYUE` · independent participant (no institutional affiliation)**

Read this file first. **This package is a replacement candidate for attempt 1**, not an addition:
attempt 1 shipped a zero-training replay of one demonstration; this one ships the organizers' own
ACT baseline (`checkpoint-40000`) wrapped in a policy server that actually reads observations.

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
checkpoint, which sees the three cameras and the 77-dim joint vector.

## 2. What the policy is

`policy/act_policy.py` is a client: it calls `GetObservation` / `Step` on `ECM27_EVAL_ENDPOINT`,
exactly like attempt 1. Weights are baked into the image; nothing is downloaded at runtime.

| Item | Value |
| --- | --- |
| Checkpoint | `sgeaichallenge/ecm27_sim_track` → `checkpoint-40000/pretrained_model` |
| sha256 (model.safetensors) | `065552ca4c31e9c11bb21e9894087d65c29067a784959dcdc76d1d060bd35af2` |
| Chunk / reuse | chunk 100, reuse **10** (`ECM27_ACT_REUSE`, 1 = every step) |
| Action dim | model 20 (legacy) → **19** by the README wheel formula |
| Gripper | passes through as ±1 (negative = closed), as in the training data |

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
ghcr.io/guyuezheng33-ai/ecm327-policy-act@sha256:0101487e270d423b9a7fdd27d3c2a5621606c546c22ea0fc76393bc606844194
```

Anonymous pull verified against the registry index (`linux/amd64`), built by CI from commit
`456c3e7`. Pin the digest, not `:act`. The attempt-1 replay image
(`ghcr.io/guyuezheng33-ai/ecm327-policy@sha256:5cd45f73…428daea`) is unchanged and still pullable
if the organizers want to compare the two.

**B. Build from source in this package**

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
- `pytest tests`: 35 pass (7 of them ACT-specific), ruff clean.
- Attempt-1 replay path re-run after the shared `smoke_local.py` edit: still **PASS**.

## 7. Boundaries, stated up front

- The checkpoint was trained on demonstrations whose base never moves (std 0). The evaluator
  randomises the base ±10 cm / ±10°. **This is a distribution shift we cannot test here.** A low
  score is a live possibility; a crash or an illegal action is not, within what we could measure.
- No fine-tuning. With no GPU and no simulator, "we improved the weights" would be unverifiable,
  so it was not attempted.
- The base channels carry small non-zero residuals (max 0.31, mean 0.039). Left as-is rather than
  clipped, because clipping would substitute an unverified behaviour for the checkpoint's own.
- No `delta_*` numbers appear anywhere in this package. The Data Rx ledger's calibration
  statistics remain `null` — nothing has been settled, and writing `0` would be a fake measurement.

## 8. The Data Rx bundle (unchanged from attempt 1)

`docs/rx_card.md` / `docs/rx_card.json` — 166 picked / 190 dropped of 373, 15 of 77 observation
dimensions actually moving, expected gain `null` (`unverified: no_ab_result`), selection rule
`coverage_v2` (batch-stratified farthest-point sampling, deterministic). `docs/result.md` and
`docs/result_v2.md` are the negative result and its fix: v1 "cheapest frames first" was **+8.9 %**
worse than full data and was replaced; v2 costs **4.5 %** against full data but beats a random
subset by 5.0–13.0 % in every fold. Verdict recorded as **partial**, not as success.

