"""把 373 条真实演示压成一条"平均动作轨迹"（零训练基线）。

做法：每条 episode 的 action 按帧索引线性重采样到 N 步，逐维取均值；
四元数逐条归一化后再平均并重新归一化；20 维 legacy 底盘（w1..w4）按官方公式换成 19 维 [vx,vy,wz]。

输出 ``mean_traj.npz``：``traj`` (N,19) float32 + 元信息。
这不是"训练"，不退化成"抄一条"：均值轨迹是行为克隆的最弱基线，用来验证提交链路是否通。
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)

# 参数只在 main() 里解析：import 时读 sys.argv 会把 pytest 的参数当路径/步数。
DEFAULT_ROOT = r"F:\sea_data\ecm2027\Roco_ChamberTask_LeRobot_v30"
DEFAULT_OUT = Path(__file__).parent / "mean_traj.npz"
DEFAULT_N = 900


def _positional(argv: list[str]) -> list[str]:
    """位置参数只认 root/out/N；`--keep-base` 这类旗标不算。"""
    return [a for a in argv if not a.startswith("--")]


def load_actions(inst: Path) -> np.ndarray | None:
    import pyarrow.parquet as pq

    pqf = sorted((inst / "data").glob("chunk-*/*.parquet"))
    if not pqf:
        return None
    try:
        tbl = pq.read_table(pqf[0], columns=["action"])
        return np.asarray(tbl.column("action").to_pylist(), dtype=np.float64)
    except Exception:  # noqa: BLE001
        return None


def to_19(a: np.ndarray) -> np.ndarray:
    """20 维 legacy → 19 维（官方公式；禁止截断）。"""
    if a.shape[1] == 19:
        return a
    out = np.zeros((len(a), 19), dtype=np.float64)
    out[:, :16] = a[:, :16]
    w = a[:, 16:20]
    out[:, 16] = (w[:, 0] + w[:, 1] + w[:, 2] + w[:, 3]) / 4.0
    out[:, 17] = (-w[:, 0] + w[:, 1] + w[:, 2] - w[:, 3]) / 4.0
    out[:, 18] = (-w[:, 0] + w[:, 1] - w[:, 2] + w[:, 3]) / 4.0
    return out


def norm_quat(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n < 1e-8] = 1.0
    return x / n


def n_rows(inst: Path) -> int:
    """只读 parquet 元数据数行，用来算这条演示的真实时长。"""
    import pyarrow.parquet as pq

    pqf = sorted((inst / "data").glob("chunk-*/*.parquet"))
    total = 0
    for p in pqf:
        try:
            total += int(pq.ParquetFile(p).metadata.num_rows)
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug('skip %s: %s', p, exc)
            continue
    return total


def fps_of(inst: Path) -> float:
    info = inst.parent.parent / "meta" / "info.json"
    try:
        return float(json.loads(info.read_text(encoding="utf-8")).get("fps", 30.0))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return 30.0


def main() -> int:
    pos = _positional(sys.argv[1:])
    root = Path(pos[0]) if len(pos) > 0 else Path(DEFAULT_ROOT)
    out = Path(pos[1]) if len(pos) > 1 else DEFAULT_OUT
    n = int(pos[2]) if len(pos) > 2 else DEFAULT_N
    insts = sorted([d for d in root.rglob("file-000.parquet") if (d.parent.parent.name == "data")])
    dirs = sorted({p.parent.parent.parent for p in insts})
    print("instances", len(dirs))
    acc = np.zeros((n, 19), dtype=np.float64)
    used = 0
    durations = []
    for d in dirs:
        rows = n_rows(d)
        if rows >= 50:
            durations.append(rows / fps_of(d))
        a = load_actions(d)
        if a is None or len(a) < 50:
            continue
        a19 = to_19(a)
        a19[:, 3:7] = norm_quat(a19[:, 3:7])
        a19[:, 10:14] = norm_quat(a19[:, 10:14])
        idx = np.linspace(0, len(a19) - 1, n)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(lo + 1, len(a19) - 1)
        frac = (idx - lo)[:, None]
        acc += a19[lo] * (1 - frac) + a19[hi] * frac
        used += 1
    traj = acc / max(used, 1)
    traj[:, 3:7] = norm_quat(traj[:, 3:7])
    traj[:, 10:14] = norm_quat(traj[:, 10:14])
    traj[:, 0:3] = np.clip(traj[:, 0:3], -10, 10)
    traj[:, 7:10] = np.clip(traj[:, 7:10], -10, 10)
    # 底盘通道归零：官方 reset 锚点固定 (0.40,-0.85,0)、腔体与收纳箱位置固定，任务是原地操作。
    # 373 条演示的轮速方向不一致，均值残留 net +4.1 m / -2.4 rad——回放出去就是走出工作区。
    # 需要保留残余轮速时加 --keep-base（仅用于对照实验）。
    base_note = "zeroed"
    if "--keep-base" not in sys.argv:
        traj[:, 16:19] = 0.0
    else:
        base_note = "kept"
    traj[:, 16:19] = np.clip(traj[:, 16:19], -10, 10)
    duration_s = float(np.median(durations)) if durations else float(n) / 30.0
    np.savez_compressed(out, traj=traj.astype(np.float32),
                        n_episodes=np.array([used]), n_steps=np.array([n]),
                        duration_s=np.array([duration_s], dtype=np.float64))
    steps_at_50hz = round(duration_s / 0.02)
    print("saved", out, traj.shape, "used", used, "| base", base_note)
    print(f"duration median {duration_s:.2f} s -> {steps_at_50hz} 控制步 @0.02 s"
          f"（旧口径 10500 步 = 210.0 s，慢 {210.0 / max(duration_s, 1e-6) - 1:.0%}）")
    print("duration range", round(min(durations), 2) if durations else None,
          round(max(durations), 2) if durations else None)
    print("range", np.round(traj.min(0), 3)[:6], np.round(traj.max(0), 3)[:6])
    print(json.dumps({"mean_abs_step": float(np.abs(np.diff(traj, axis=0)).mean()),
                      "gripper_l_range": [float(traj[:, 14].min()), float(traj[:, 14].max())],
                      "gripper_r_range": [float(traj[:, 15].min()), float(traj[:, 15].max())]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
