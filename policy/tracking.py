"""参考轨迹的位姿纠偏（把"盲回放"变成"参考跟踪"）。

背景：``mean_policy`` 原来只按时间回放 900 帧平均动作，观测进了 `act()` 却没用。
真机演示平均出来的轨迹在接触类任务上必然偏——臂端一旦落后，后头所有帧都错位。
这里加一层**有界的位姿反馈**：命令 = 参考位姿 + 增益 ×（参考 − 实测），
位置/姿态纠偏量都被硬上限卡住，且当实测与参考差得离谱（多半是坐标系或单位不匹配）时
自动退回纯回放。

**默认关闭（GAIN_POS = GAIN_ROT = 0）**，原因不是保守，而是实测把前提打掉了：
官方 19 维动作的 [0:7]/[7:14] 是双臂绝对位姿，观测里也有 `eef_pos` / `eef_quat`，
但两者在数据里**不同框**——24 条 batch2 源 HDF5 上，`eef_pos` 与
`raw_action/{l,r}pose_abs` 平移的中位差 **1.556 m（1.228–1.724）**，同框判定 **0/24**；
`eef_quat` 转成旋转矩阵后与同帧位姿矩阵在两种分量顺序 × 转置共四种组合下最优中位误差
**1.27**，同样对不上。也就是说 `(参考 − 实测)` 是一个带米级系统偏差的向量，
拿它做比例修正会把臂主动推向错方向，比纯回放更差。

证据与复现：`edmg/framecheck.py` → `artifacts/ecm2027/framecheck.{json,md}`。
所以这层代码**保留但默认不生效**：它把"想做的改进"和"为什么不能做"一起钉在仓库里，
而不是留一句"本来可以更强"。要启用得显式设 `ECM27_TRACK=1`，且只应在观测与动作
确认同框的设备/仿真器上启用。

三条纪律（启用后）：
1. **有界**：位置纠偏 ≤ :data:`MAX_CORR_POS_M`，姿态纠偏 ≤ :data:`MAX_CORR_ANG_RAD`；
2. **可关**：增益 0 = 完全等于旧行为，便于对照（当前默认即如此）；
3. **不猜**：差超过 :data:`FALLBACK_DIST_M` 就当不可比，退回纯回放，不在可疑信号上发力。
"""

from __future__ import annotations

import numpy as np

GAIN_POS = 0.0            # 默认 0：实测观测与动作不同框（见模块 docstring），纠偏会推错方向
GAIN_ROT = 0.0            # 同上；这一类"看起来能更强"的改动必须先过 framecheck
MAX_CORR_POS_M = 0.15     # 单步位置纠偏上限（臂端 15 cm）
MAX_CORR_ANG_RAD = 0.349  # 单步姿态纠偏上限（20°）
FALLBACK_DIST_M = 1.0     # 实测与参考差 >1 m → 认为不可比，退回纯回放

# 显式启用时才用的增益（ECM27_TRACK=1）。写成常量而不是散在调用点，
# 免得"默认关"和"开多大"两件事分别漂。
ENABLED_GAINS = {"gain_pos": 0.6, "gain_rot": 0.5}


def unit(q: np.ndarray) -> np.ndarray:
    """四元数归一化；退化时返回单位四元数（w=1），不抛异常。"""
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton 积，约定 (w, x, y, z)。"""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def qconj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def q_to_rotvec(q: np.ndarray) -> np.ndarray:
    """四元数 → 旋转向量（axis·angle，最短路径）。"""
    q = unit(q)
    if q[0] < 0:                      # 取最短弧
        q = -q
    w = float(np.clip(q[0], -1.0, 1.0))
    v = q[1:]
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        return np.zeros(3)
    angle = 2.0 * np.arctan2(s, w)
    return v / s * angle


def rotvec_to_q(rv: np.ndarray) -> np.ndarray:
    rv = np.asarray(rv, dtype=np.float64)
    angle = float(np.linalg.norm(rv))
    if angle < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = rv / angle
    h = 0.5 * angle
    return np.concatenate([[np.cos(h)], axis * np.sin(h)])


def correct_pose(ref_pos: np.ndarray, obs_pos: np.ndarray,
                 gain: float = GAIN_POS,
                 limit: float = MAX_CORR_POS_M) -> np.ndarray:
    """位置：ref + gain·(ref − obs)，纠偏向量按 limit 截断。"""
    ref_pos = np.asarray(ref_pos, dtype=np.float64)
    obs_pos = np.asarray(obs_pos, dtype=np.float64)
    corr = float(gain) * (ref_pos - obs_pos)
    n = float(np.linalg.norm(corr))
    if n > limit:
        corr *= limit / n
    return ref_pos + corr


def correct_quat(ref_q: np.ndarray, obs_q: np.ndarray,
                 gain: float = GAIN_ROT,
                 limit: float = MAX_CORR_ANG_RAD) -> np.ndarray:
    """姿态：从实测朝参考转 gain 倍角误差（≤ limit），返回新命令四元数。"""
    ref_q, obs_q = unit(ref_q), unit(obs_q)
    err = q_to_rotvec(qmul(ref_q, qconj(obs_q)))     # 实测 → 参考 的误差
    n = float(np.linalg.norm(err))
    if n > limit:
        err *= limit / n
    return unit(qmul(rotvec_to_q(float(gain) * err), obs_q))


def correct_row(row: np.ndarray, obs: dict | None = None, *,
                gain_pos: float = GAIN_POS, gain_rot: float = GAIN_ROT) -> tuple[np.ndarray, dict]:
    """对一行 19 维命令做位姿纠偏，返回 (新命令, 诊断)。

    行布局：[0:3] 左臂位置 [3:7] 左臂四元数 [7:10] 右臂位置 [10:14] 右臂四元数
             [14] 左夹爪 [15] 右夹爪 [16:19] 底盘。
    """
    out = np.array(row, dtype=np.float32, copy=True)
    info = {"applied": False, "reason": "no_obs", "pos_err_m": None, "ang_err_rad": None}
    if obs is None or gain_pos <= 0 and gain_rot <= 0:
        return out, info
    eef_pos = obs.get("eef_pos")
    eef_quat = obs.get("eef_quat")
    if eef_pos is None or eef_quat is None:
        return out, info

    eef_pos = np.asarray(eef_pos, dtype=np.float64).reshape(2, 3)
    eef_quat = np.asarray(eef_quat, dtype=np.float64).reshape(2, 4)

    for side, (p0, q0) in enumerate(((0, 3), (7, 10))):
        ref_p = np.asarray(out[p0:p0 + 3], dtype=np.float64)
        ref_q = np.asarray(out[q0:q0 + 4], dtype=np.float64)
        if not np.all(np.isfinite(ref_p)) or not np.all(np.isfinite(ref_q)):
            info["reason"] = "non_finite_ref"
            return np.array(row, dtype=np.float32, copy=True), info

        dist = float(np.linalg.norm(ref_p - eef_pos[side]))
        if not np.isfinite(dist):
            info["reason"] = "non_finite_obs"
            return np.array(row, dtype=np.float32, copy=True), info
        if dist > FALLBACK_DIST_M:
            return np.array(row, dtype=np.float32, copy=True), {
                "applied": False, "reason": "obs_too_far", "pos_err_m": round(dist, 4),
                "ang_err_rad": None}

        if gain_pos > 0:
            out[p0:p0 + 3] = correct_pose(ref_p, eef_pos[side], gain_pos).astype(np.float32)
        if gain_rot > 0:
            out[q0:q0 + 4] = unit(correct_quat(ref_q, eef_quat[side], gain_rot)).astype(np.float32)
        info["pos_err_m"] = round(max(dist, info["pos_err_m"] or 0.0), 4)
        ang = float(np.linalg.norm(q_to_rotvec(qmul(unit(ref_q), qconj(unit(eef_quat[side]))))))
        info["ang_err_rad"] = round(max(ang, info["ang_err_rad"] or 0.0), 4)

    info["applied"] = True
    info["reason"] = "tracking"
    return out, info
