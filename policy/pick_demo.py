"""从 373 条演示里挑一条整条回放（medoid），替换"平均轨迹"作为提交件。

**为什么不做均值**：夹爪是 0/1 指令，各演示的抓取时刻不同，均值把开合抹平成几乎不动的手
（实测 16 个位姿通道每步幅值 0.0030、夹爪只翻转 2 次）；medoid 是"真的有人做成过"的一条完整
动作（每步幅值 0.0145、夹爪翻转 8 次 = 4 次开合，与六个子任务对得上）。这是结构判断，
不是分数判断——本机没有仿真器。

**为什么单独一个文件**：`build_mean_traj.py` 保持原样、可复算旧提交件；本文件只做加法，
两种取法并存，谁跑哪条由命令决定，不互相覆盖。

输出与 `mean_traj.npz` 同构（文件名沿用，镜像里路径写死）：
``traj`` (N,19) float32 + ``n_episodes`` / ``n_steps`` / ``duration_s`` / ``pick`` / ``source``。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# 参数只在 main() 里解析：import 时读 sys.argv 会在 pytest 下把测试参数当成路径/步数，
# 三参以上直接 ValueError（曾被 `pytest --tb=short` 触发收集失败）。
DEFAULT_ROOT = r"F:\sea_data\ecm2027\Roco_ChamberTask_LeRobot_v30"
DEFAULT_OUT = Path(__file__).parent / "mean_traj.npz"
DEFAULT_N = 900


def _positional(argv: list[str]) -> list[str]:
    """只留位置参数（root/out/N）；`--pool <path>` 这种成对旗标连同取值一起丢掉。"""
    out: list[str] = []
    i = 0
    while i < len(argv):
        if argv[i].startswith("--"):
            i += 2 if argv[i] == "--pool" else 1
            continue
        out.append(argv[i])
        i += 1
    return out


def pool_names(card_path: str) -> set[str] | None:
    """可选：只从处方卡 picked 的 episode 里挑（卡说烧哪些，就在那些里挑）。"""
    if not card_path:
        return None
    card = json.loads(Path(card_path).read_text(encoding="utf-8"))
    return {str(p["episode"]).split("/")[-1] for p in card.get("picked") or []}


def to_19(a: np.ndarray) -> np.ndarray:
    """20 维 legacy 底盘 → 19 维（官方公式；禁止截断）。"""
    if a.shape[1] == 19:
        return a
    out = np.zeros((len(a), 19), dtype=np.float64)
    out[:, :16] = a[:, :16]
    w = a[:, 16:20]
    out[:, 16] = (w[:, 0] + w[:, 1] + w[:, 2] + w[:, 3]) / 4.0
    out[:, 17] = (-w[:, 0] + w[:, 1] + w[:, 2] - w[:, 3]) / 4.0
    out[:, 18] = (-w[:, 0] + w[:, 1] - w[:, 2] + w[:, 3]) / 4.0
    return out


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n < 1e-8] = 1.0
    return x / n


def resample(a: np.ndarray, n: int | None = None) -> np.ndarray:
    """按帧索引线性重采样到 n 步：铺满整条，而不是只取开头。"""
    n = DEFAULT_N if n is None else n
    idx = np.linspace(0, len(a) - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(a) - 1)
    frac = (idx - lo)[:, None]
    return a[lo] * (1 - frac) + a[hi] * frac


def medoid(stack: np.ndarray) -> int:
    """离均值最近的那条（L2，展平后比较）；本函数只选，不改写轨迹。"""
    mean = stack.mean(0).reshape(1, -1)
    d = np.linalg.norm(stack.reshape(len(stack), -1) - mean, axis=1)
    return int(np.argmin(d))


def _arg(flag: str, default: str) -> str:
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def _load(path: Path) -> tuple[np.ndarray, int] | None:
    """读一条演示的 action 与行数；坏文件返回 None，由调用方跳过（不中断整批）。"""
    import pyarrow.parquet as pq

    try:
        a = np.asarray(pq.read_table(path, columns=["action"]).column("action").to_pylist(),
                       dtype=np.float64)
        rows = int(pq.ParquetFile(path).metadata.num_rows)
    except (OSError, ValueError, KeyError, pq.ArrowInvalid):
        return None
    return a, rows


def main() -> int:
    pos = _positional(sys.argv[1:])
    root = Path(pos[0]) if len(pos) > 0 else Path(DEFAULT_ROOT)
    out = Path(pos[1]) if len(pos) > 1 else DEFAULT_OUT
    n = int(pos[2]) if len(pos) > 2 else DEFAULT_N
    allow = pool_names(_arg("--pool", ""))
    insts = sorted({p.parent.parent.parent for p in root.rglob("file-000.parquet")
                    if p.parent.parent.name == "data"})
    if allow:
        insts = [d for d in insts if d.name in allow] or insts
    trajs, names, durs = [], [], []
    for d in insts:
        pqf = sorted((d / "data").glob("chunk-*/*.parquet"))
        if not pqf:
            continue
        loaded = _load(pqf[0])
        if loaded is None:
            continue
        a, rows = loaded
        if len(a) < 50:
            continue
        fps = 30.0
        try:
            fps = float(json.loads((d.parent.parent / "meta" / "info.json")
                                   .read_text(encoding="utf-8")).get("fps", 30.0))
        except (OSError, ValueError, TypeError):
            pass
        a19 = to_19(a)
        a19[:, 3:7] = _unit(a19[:, 3:7])
        a19[:, 10:14] = _unit(a19[:, 10:14])
        trajs.append(resample(a19, n))
        names.append(d.name)
        durs.append(rows / fps)
    if not trajs:
        print("no demonstrations found")
        return 2
    stack = np.stack(trajs)
    k = medoid(stack)
    traj = stack[k].copy()
    traj[:, 3:7] = _unit(traj[:, 3:7])
    traj[:, 10:14] = _unit(traj[:, 10:14])
    traj[:, 0:3] = np.clip(traj[:, 0:3], -10, 10)
    traj[:, 7:10] = np.clip(traj[:, 7:10], -10, 10)
    # 底盘通道归零：reset 锚点固定、任务是原地操作；单条演示的轮速也会积出净位移。
    traj[:, 16:19] = 0.0
    duration_s = float(durs[k])
    np.savez_compressed(out, traj=traj.astype(np.float32),
                        n_episodes=np.array([len(trajs)]), n_steps=np.array([n]),
                        duration_s=np.array([duration_s], dtype=np.float64),
                        pick=np.array(["medoid"]), source=np.array([names[k]]))
    print("saved", out, traj.shape, "| used", len(trajs), "| source", names[k])
    print(f"duration {duration_s:.2f} s -> {round(duration_s / 0.02)} 控制步 @0.02 s")
    print(json.dumps({"mean_abs_step_16": float(np.abs(np.diff(traj[:, :16], axis=0)).mean()),
                      "grip_binary_share": float((traj[:, 14:16] > 0.5).mean()),
                      "grip_flips": int(np.abs(np.diff((traj[:, 14:16] > 0.5).astype(int),
                                                       axis=0)).sum())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
