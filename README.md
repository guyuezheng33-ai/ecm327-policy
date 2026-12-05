# ECM-327 · SG Embodied AI Challenge 2027 — probe submission

Zero-training, analytic policy used **only to obtain the organizers' per-milestone
scoring report** on our first of five allowed submissions. It is not a learned model.

## Published image

```
ghcr.io/guyuezheng33-ai/ecm327-policy:latest
linux/amd64 · 9 layers
digest sha256:5cd45f736782b43a250713c31a7d1674b0ed478d9130b0af298bcf522428daea
```

Pulls anonymously (verified with an unauthenticated registry token, no `docker login`):

```bash
docker pull ghcr.io/guyuezheng33-ai/ecm327-policy:latest
```

If GHCR is unreachable from the evaluation host, the same image is attached to every
Actions run as `ecm327-policy-image` (`docker save` tarball, 14-day retention).

## What this policy does

1. Loads `policy/mean_traj.npz` — a 900×19 action trajectory taken from **one real human
   demonstration**, not an average: the demonstration closest (L2, after resampling all 373 to
   a common length) to the mean of the pool. Quaternions re-normalized, 20-dim legacy base
   command converted with the official 19-dim formula, values clipped.
2. Serves the official gRPC contract `ecm27.policy.v1.Policy`
   (`GetObservation` / `Step`) using `robofinals/distributed/grpc_policy.py`.
3. Per environment, replays that trajectory from index 0 and holds the final frame.
   The replay tempo is **derived, not hardcoded**: the npz stores `duration_s` of the chosen
   demonstration (123.83 s), so the policy steps at `duration / 0.02 = 6192` steps and then holds.

**Why one demonstration instead of the mean.** The grippers are 0/1 commands and the 373
demonstrations grasp at different moments, so averaging smears the hand into something that
barely moves: mean-abs step 0.0030 over the 16 pose channels and **2** gripper transitions,
versus **0.0145** and **8** (four open/close cycles, matching the six subtasks' grasp count) for
the chosen demonstration. A trajectory that nobody actually performed cannot be expected to
complete milestones; one that somebody did is at least a coherent attempt. This is a structural
argument, not a score claim — no simulator was available on the authoring machine.

Rebuild with `python policy/pick_demo.py` (medoid is the default);
`--pool <rx_card.json>` restricts the candidate pool to the episodes a prescription card picked.

Deliberately no learning, no vision input, no internet access at runtime.

## Base motion is zeroed on purpose

The 373 demonstrations disagree on wheel direction (different operators, different
starting offsets). Averaging them leaves a residual base velocity that integrates to
**+4.10 m of lateral drift and −2.40 rad of yaw over one episode** — the robot would
leave the workspace and score nothing. The task is in-place manipulation (chamber
half-width 0.344 m, box centre 0.70 m, fixed reset anchor), so `mean_traj.npz` keeps
the base channels at zero. `policy/build_mean_traj.py --keep-base` reproduces the
unfixed *mean* trajectory for comparison (the shipped one is a single demonstration;
its base channels are zeroed the same way, since a real operator also steers); the
gate checks the net displacement against a 0.5 m budget.

## Interface respected

- action: 19-dim float32 — `0:7` left arm pose, `7:14` right arm pose, `14/15` grippers
  (negative = closed), `16:19` base velocity.
- All values clipped to the documented bounds (arm ±10 m, base ±10) so the evaluator
  never returns `INVALID_ARGUMENT`.
- Works for 1–27 environments; state resets on `terminated` / `truncated`.

## Build

```bash
docker buildx build --platform linux/amd64 -t ecm327-policy:latest .
```

The image is also built and published to GHCR by `.github/workflows/build-policy-image.yml`
(`ghcr.io/<owner>/ecm327-policy:latest`, plus a `docker save` tar as a fallback artifact).

## Local check (no evaluator needed)

```bash
python policy/smoke_local.py --envs 9 --steps 40    # fake gRPC server, asserts dims/bounds/NaN
```

## Pose correction ships **disabled** — and here is the measurement that decided it

The obvious upgrade over blind replay is a proportional tracker:
`command = reference + gain · (reference − measured)`, using the `eef_pos` / `eef_quat`
fields that the evaluator already sends. It is implemented (`policy/tracking.py`,
16 tests) and wired behind `ECM27_TRACK=1`, but the default gain is **0**.

Reason: the premise — that observations and the 19-dim action live in the same frame —
does not hold in this dataset. Measured on 24 source HDF5 episodes
(`ChamberServiceTask_*/galbot_success.hdf5`):

| quantity | measured | required |
| --- | --- | --- |
| `eef_pos` vs `raw_action/{l,r}pose_abs` translation, median over episodes | **1.556 m** (1.228–1.724) | < 0.01 m |
| `eef_quat` → rotation matrix vs same-frame pose block, best of {wxyz, xyzw} × {R, Rᵀ} | **1.27** | < 0.02 |
| episodes judged same-frame | **0 / 24** | 24 / 24 |

With a metre-level systematic bias, `(reference − measured)` points in the wrong
direction; a bounded correction is still a *wrong* correction and scores worse than
replay. So the honest submission is replay, and the rejected upgrade is documented in
code, tests (`test_default_gains_are_off`) and the gate's evidence bundle, rather than
left as a "we could have done better" footnote.

## Tests & CI

```bash
python -m ruff check policy tests
python -m pytest tests -q        # 28 tests: tracking math, tempo mapping, bounds, defaults, medoid picking
```

`.github/workflows/tests.yml` runs lint + tests + an import of the submission entrypoint
on every push, so "tests pass" is a public, checkable fact instead of a claim.
The image build (`build-policy-image.yml`) additionally asserts at build time that the
shipped gains are zero, so a future edit cannot silently enable an unvalidated loop.

## Layout

```
Dockerfile                       # python:3.12-slim, offline, ENTRYPOINT python mean_policy.py
policy/pick_demo.py              # rebuild mean_traj.npz (medoid of the demonstrations)
policy/pick_demo.py --pool <rx_card.json>   # restrict candidates to picked episodes
policy/mean_traj.npz             # 900 × 19 float32
policy/mean_policy.py            # gRPC entrypoint
policy/smoke_local.py            # local fake-evaluator smoke test
robofinals/                      # official client/proto code from ecm2027_sim_track
ref/                             # untouched copies of the official Dockerfile / example policy / proto
```
