"""离线自检：拿真实演示的「真图像 + 真关节」喂 act_policy 的运行时，看三件事。

1. **时延**：真实 480×640 帧的 resize 与三路图像进网络的代价，是否落在 300 min/集预算内。
2. **像不像人**：夹爪翻转次数、底盘指令是否为 0、动作是否平滑（相邻步差）。
3. **对不对**：和数据集里的真值动作比，按通道组算 MAE——这是 `docs/ACT_CPU_PROBE.md` 里
   那组数字的运行时复现（同一检查点、同一归一化）。

不碰仿真、不联网，纯 CPU。用法：

    python policy/act_selfcheck.py --manifest F:\\sea_data\\ecm27_eval\\act_probe_data\\manifest.json \
        --ckpt F:\\sea_data\\ecm27_eval\\ckpt\\checkpoint-40000\\pretrained_model --samples 24 --reuse 10
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from policy.act_policy import ACTRuntime

GROUPS = {"left_arm_pos": slice(0, 3), "left_arm_rot": slice(3, 7), "right_arm_pos": slice(7, 10),
          "right_arm_rot": slice(10, 14), "grippers": slice(14, 16)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--reuse", type=int, default=10)
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    man = json.loads(Path(args.manifest).read_text())
    entry = next((m for m in man if not args.name or m["name"] == args.name), man[0])
    name, T = entry["name"], int(entry["T"])
    root = Path(args.manifest).parent
    state = np.load(root / f"{name}_state.npy").astype(np.float32)
    action = np.load(root / f"{name}_action.npy").astype(np.float32)
    caps = {c.split("observation.images.")[-1]: cv2.VideoCapture(p) for c, p in entry["videos"].items()}

    rt = ACTRuntime(args.ckpt, reuse=args.reuse)
    print(f"[selfcheck] episode={name} T={T} chunk={rt.cfg.chunk_size} reuse={args.reuse}"
          f" action_dim={rt.action_dim}", flush=True)

    ts = np.unique(np.linspace(int(0.02 * T), int(0.98 * T), args.samples).round().astype(int))
    rows, gts, lat = [], [], []
    for t in ts:
        frames = {}
        for cam, cap in caps.items():
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t))
            ok, fr = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(t) - 1))
                ok, fr = cap.read()
            if not ok:
                raise RuntimeError(f"frame {t} unreadable for {cam}")
            frames[cam] = fr[:, :, ::-1].copy()          # BGR -> RGB，对齐观测约定
        obs = dict(frames, joint_pos=state[t])
        t0 = time.perf_counter()
        rt.reset(0)                                       # 每次重新起块：测的是"冷启动"单步
        row = rt.act([obs])[0]
        lat.append(time.perf_counter() - t0)
        rows.append(row)
        gts.append(action[t])
    for c in caps.values():
        c.release()

    rows = np.stack(rows)
    gts = np.stack(gts)
    lat = np.array(lat) * 1000
    print(f"[selfcheck] latency: median {np.median(lat):.0f} ms  p90 {np.percentile(lat, 90):.0f} ms"
          f"  (含冷启动重算，单集 45000 步按 reuse={args.reuse} 折算 "
          f"{(45000 / args.reuse) * np.median(lat) / 1000 / 60:.1f} min)", flush=True)

    for g, s in GROUPS.items():
        mae = float(np.mean(np.abs(rows[:, s] - gts[:, s])))
        std = float(np.std(gts[:, s]))
        print(f"[selfcheck] {g:14s} MAE {mae:.4f}  GTstd {std:.4f}  归一化 {mae / max(std, 1e-6):.3f}", flush=True)

    grip = rows[:, 15]
    flips = int(np.sum(np.abs(np.diff(np.sign(grip))) > 0))
    base = rows[:, 16:19]
    print(f"[selfcheck] right gripper flips={flips}  base max|.|={np.abs(base).max():.4f}"
          f"  base mean|.|={np.abs(base).mean():.4f}", flush=True)
    d = np.abs(np.diff(rows[:, 0:14], axis=0))
    print(f"[selfcheck] step-to-step |d arm| median {np.median(d):.4f}  p90 {np.percentile(d, 90):.4f}", flush=True)

    bad = int(np.sum(~np.isfinite(rows)))
    print(f"[selfcheck] non-finite={bad}", flush=True)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
