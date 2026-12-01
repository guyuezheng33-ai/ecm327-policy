# ECM-327 · SG Embodied AI Challenge 2027 — probe submission

Zero-training, analytic policy used **only to obtain the organizers' per-milestone
scoring report** on our first of five allowed submissions. It is not a learned model.

## What this policy does

1. Loads `policy/mean_traj.npz` — a 900×19 action trajectory obtained by resampling
   373 real human demonstrations of `ChamberServiceTask` to a common length and
   averaging them (quaternions re-normalized, 20-dim legacy base command converted
   to the official 19-dim formula, then clipped).
2. Serves the official gRPC contract `ecm27.policy.v1.Policy`
   (`GetObservation` / `Step`) using `robofinals/distributed/grpc_policy.py`.
3. Per environment, replays the mean trajectory from index 0 and holds the final
   frame after the trajectory ends. `ECM27_TOTAL_STEPS` (default 10500) controls when
   the process exits.

Deliberately no learning, no vision input, no internet access at runtime.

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

## Layout

```
Dockerfile                       # python:3.12-slim, offline, ENTRYPOINT python mean_policy.py
policy/build_mean_traj.py        # rebuild mean_traj.npz from a local dataset root
policy/mean_traj.npz             # 900 × 19 float32
policy/mean_policy.py            # gRPC entrypoint
policy/smoke_local.py            # local fake-evaluator smoke test
robofinals/                      # official client/proto code from ecm2027_sim_track
ref/                             # untouched copies of the official Dockerfile / example policy / proto
```
