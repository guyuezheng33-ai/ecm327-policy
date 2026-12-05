"""把 373 条真实演示压成一条可回放的动作轨迹（零训练基线）。

三种取法，`--pick` 选：

- ``mean``：逐维均值。最弱基线，也是 v1 提交件用的那条；缺点写在下面。
- ``medoid``（默认）：先算均值，再挑**离均值最近的那条真实演示**整条回放。
- ``blend``：动作维度取 ``0.5*mean + 0.5*medoid``，夹爪通道直接取 medoid。

为什么默认换掉均值：夹爪是 0/1 指令，373 条演示的抓取时刻各不相同，均值把
"张开—抓住—放开"抹成一条几乎不动的手（实测每步幅值 0.0030，夹爪只翻转 2 次）；
medoid 是"真的有人做成过"的一条完整动作（每步幅值 0.0145，夹爪翻转 8 次 = 4 次开合，
与 6 个子任务的开合次数对得上）。这是结构判断，不是分数判断——本机没有仿真器。

其余处理不变：20 维 legacy 底盘按官方公式折成 19 维、四元数逐帧归一化、底盘通道归零
（373 条演示的轮速方向不一致，均值残留 net +4.1 m / -2.4 rad）。

输出 ``mean_traj.npz``（文件名沿用，镜像里路径写死）：``traj`` (N,19) float32 + 元信息。
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else r"F:\sea_data\ecm2027\Roco_ChamberTask_LeRobot_v30")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).parent / "mean_traj.npz")
N = int(sys.argv[3]) if len(sys.argv) > 3 else 900


def _arg(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


PICK = _arg("--pick", "medoid")
POOL = _arg("--pool", "")


def pool_names(path: str) -> set[str] | None:
    """可选：只从处方卡 picked 的 episode 里挑（卡说烧哪些，策略就回放其中的一条）。"""
    if not path:
        return None
    card = json.loads(Path(path).read_text(encoding="utf-8"))
    return {str(p["episode"]).split("/")[-1] for p in card.get("picked") or []}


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
            LOGGER.debug("skip %s: %s", p, exc)
            continue
    return total


def fps_of(inst: Path) -> float:
    info = inst.parent.parent / "meta" / "info.json"
    try:
        return float(json.loads(info.read_text(encoding="utf-8")).get("fps", 30.0))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return 30.0


def resample(a19: np.ndarray) -> np.ndarray:
    idx = np.linspace(0, len(a19) - 1, N)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(a19) - 1)
    frac = (idx - lo)[:, None]
    return a19[lo] * (1 - frac) + a19[hi] * frac


def main() -> int:
    insts = sorted([d for d in ROOT.rglob("file-000.parquet") if (d.parent.parent.name == "data")])
    dirs = sorted({p.parent.parent.parent for p in insts})
    allow = pool_names(POOL)
    if allow:
        dirs = [d for d in dirs if d.name in allow] or dirs
    print("instances", len(dirs), "| pick", PICK, "| pool", POOL or "all")
    trajs: list[np.ndarray] = []
    names: list[str] = []
    durations: list[float] = []
    for d in dirs:
        rows = n_rows(d)
        a = load_actions(d)
        if a is None or len(a) < 50:
            continue
        a19 = to_19(a)
        a19[:, 3:7] = norm_quat(a19[:, 3:7])
        a19[:, 10:14] = norm_quat(a19[:, 10:14])
        trajs.append(resample(a19))
        names.append(d.name)
        durations.append(rows / fps_of(d))
    used = len(trajs)
    stack = np.stack(trajs) if trajs else np.zeros((1, N, 19))
    mean = stack.mean(0)

    d = np.linalg.norm(stack.reshape(len(stack), -1) - mean.reshape(1, -1), axis=1)
    k = int(np.argmin(d))
    source = names[k] if names else None
    if PICK == "mean":
        traj, duration_s = mean, float(np.median(durations)) if durations else N / 30.0
    elif PICK == "blend":
        traj = 0.5 * mean + 0.5 * stack[k]
        traj[:, 14:16] = stack[k][:, 14:16]
        duration_s = float(durations[k]) if durations else N / 30.0
    elif PICK == "medoid":
        traj, duration_s = stack[k], float(durations[k]) if durations else N / 30.0
    else:
        print(f"unknown --pick {PICK}; use mean|medoid|blend")
        return 2

    traj = traj.copy()
    traj[:, 3:7] = norm_quat(traj[:, 3:7])
    traj[:, 10:14] = norm_quat(traj[:, 10:14])
    traj[:, 0:3] = np.clip(traj[:, 0:3], -10, 10)
    traj[:, 7:10] = np.clip(traj[:, 7:10], -10, 10)
    # 底盘通道归零：官方 reset 锚点固定 (0.40,-0.85,0)、腔体与收纳箱位置固定，任务是原地操作。
    # 单条演示的轮速也可能带残余位移；需要时加 --keep-base 只作对照。
    base_note = "zeroed"
    if "--keep-base" not in sys.argv:
        traj[:, 16:19] = 0.0
    else:
        base_note = "kept"
    traj[:, 16:19] = np.clip(traj[:, 16:19], -10, 10)

    np.savez_compressed(OUT, traj=traj.astype(np.float32),
                        n_episodes=np.array([used]), n_steps=np.array([N]),
                        duration_s=np.array([duration_s], dtype=np.float64),
                        pick=np.array([PICK]),
                        source=np.array([source or ""]))
    steps_at_50hz = round(duration_s / 0.02)
    print("saved", OUT, traj.shape, "used", used, "| base", base_note, "| pick", PICK)
    print(f"source {source}  dist_to_mean {d[k]:.3f} (median {np.median(d):.3f})")
    print(f"duration {duration_s:.2f} s -> {steps_at_50hz} 控制步 @0.02 s")
    print(json.dumps({"mean_abs_step_16": float(np.abs(np.diff(traj[:, :16], axis=0)).mean()),
                      "grip_binary_share": float((traj[:, 14:16] > 0.5).mean()),
                      "grip_flips": int(np.abs(np.diff((traj[:, 14:16] > 0.5).astype(int), axis=0)).sum()),
                      "gripper_l_range": [float(traj[:, 14].min()), float(traj[:, 14].max())],
                      "gripper_r_range": [float(traj[:, 15].min()), float(traj[:, 15].max())]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
