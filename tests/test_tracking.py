"""参考跟踪层的判据测试：只在合成"手臂"上验方向、界限、退化与可关。

不测"能不能拿分"——那要官方仿真器，本地没有。这里只钉四条：
1. 观测等于参考时，命令逐位不变（不引入无谓扰动）；
2. 观测偏离时，纠偏方向正确、幅度被上限卡住；
3. 观测离谱（>1 m）时自动退回纯回放，不在可疑信号上发力；
4. 增益置 0 时与旧行为完全一致（可对照、可回滚）。
"""

from __future__ import annotations

import numpy as np
import pytest

from policy.tracking import (
    FALLBACK_DIST_M,
    GAIN_POS,
    GAIN_ROT,
    MAX_CORR_ANG_RAD,
    MAX_CORR_POS_M,
    correct_pose,
    correct_quat,
    correct_row,
    q_to_rotvec,
    qmul,
    rotvec_to_q,
    unit,
)

# 机制测试用"启用"时的增益；产品默认是 0（观测与动作不同框，见 edmg/framecheck.py）
_ENABLED = {"gain_pos": 0.6, "gain_rot": 0.5}


def _track(row, obs, **kw):
    return correct_row(row, obs, **{**_ENABLED, **kw})


def test_default_gains_are_off():
    """默认必须不生效：framecheck 实测观测与动作不同框（位置中位差 1.556 m、0/24 同框）。"""
    assert (GAIN_POS, GAIN_ROT) == (0.0, 0.0)


def _row(pos_l=(0.1, 0.2, 0.3), pos_r=(-0.1, 0.2, 0.3)):
    row = np.zeros(19, dtype=np.float32)
    row[0:3] = pos_l
    row[3:7] = [1.0, 0.0, 0.0, 0.0]
    row[7:10] = pos_r
    row[10:14] = [1.0, 0.0, 0.0, 0.0]
    row[14:16] = 0.5
    return row


def _obs(pos_l=(0.1, 0.2, 0.3), pos_r=(-0.1, 0.2, 0.3), quat=(1.0, 0.0, 0.0, 0.0)):
    return {"eef_pos": np.array([pos_l, pos_r], dtype=np.float32),
            "eef_quat": np.array([quat, quat], dtype=np.float32)}


# ---------- 四元数基础 ----------

def test_qmul_identity():
    q = unit(np.array([0.2, -0.3, 0.5, 0.7]))
    assert np.allclose(qmul(q, np.array([1.0, 0, 0, 0])), q)


def test_rotvec_roundtrip():
    rv = np.array([0.3, -0.2, 0.1])
    assert np.allclose(q_to_rotvec(rotvec_to_q(rv)), rv, atol=1e-9)


def test_shortest_arc():
    """q 与 −q 是同一姿态，旋转向量必须取最短弧（≤ π）。"""
    q = unit(np.array([0.1, 0.2, 0.3, 0.9]))
    assert np.linalg.norm(q_to_rotvec(-q)) <= np.pi + 1e-9
    assert np.allclose(q_to_rotvec(-q), q_to_rotvec(q), atol=1e-9)


def test_degenerate_quat_is_unit():
    assert np.allclose(unit(np.zeros(4)), [1.0, 0, 0, 0])
    assert np.allclose(correct_quat(np.zeros(4), np.zeros(4)), [1.0, 0, 0, 0])


# ---------- 位置 ----------

def test_pose_noop_when_matched():
    ref = np.array([0.1, 0.2, 0.3])
    assert np.allclose(correct_pose(ref, ref), ref)


def test_pose_moves_toward_reference():
    ref = np.array([0.0, 0.0, 0.0])
    obs = np.array([0.2, 0.0, 0.0])          # 实际落后 20 cm
    cmd = correct_pose(ref, obs, gain=1.0, limit=1.0)
    assert cmd[0] == pytest.approx(-0.2)     # 实测在 +0.2，命令落在对称外侧 → 把臂拉回 0
    assert correct_pose(ref, obs, gain=0.5, limit=1.0)[0] == pytest.approx(-0.1)


def test_pose_correction_is_capped():
    ref = np.zeros(3)
    obs = np.array([5.0, 0.0, 0.0])
    cmd = correct_pose(ref, obs, gain=1.0, limit=MAX_CORR_POS_M)
    assert np.linalg.norm(cmd - ref) == pytest.approx(MAX_CORR_POS_M)


# ---------- 姿态 ----------

def test_quat_correction_capped_and_normalised():
    ref = rotvec_to_q(np.array([0.0, 0.0, 1.2]))       # 68.8°
    obs = np.array([1.0, 0.0, 0.0, 0.0])
    cmd = correct_quat(ref, obs, gain=1.0, limit=MAX_CORR_ANG_RAD)
    assert abs(np.linalg.norm(cmd) - 1.0) < 1e-9
    assert np.linalg.norm(q_to_rotvec(cmd)) == pytest.approx(MAX_CORR_ANG_RAD, abs=1e-6)


def test_quat_full_gain_reaches_reference():
    ref = rotvec_to_q(np.array([0.0, 0.0, 0.2]))
    cmd = correct_quat(ref, np.array([1.0, 0.0, 0.0, 0.0]), gain=1.0, limit=10.0)
    assert np.allclose(unit(cmd), unit(ref), atol=1e-9)


def test_quat_noop_when_matched():
    q = rotvec_to_q(np.array([0.1, 0.2, -0.3]))
    assert np.allclose(unit(correct_quat(q, q)), unit(q), atol=1e-9)


# ---------- 整行 ----------

def test_row_noop_when_observation_matches():
    row = _row()
    out, info = _track(row, _obs())
    assert np.allclose(out, row, atol=1e-6)
    assert info["applied"] is True


def test_row_corrects_left_arm_only_toward_ref():
    row = _row(pos_l=(0.2, 0.2, 0.3))
    out, info = _track(row, _obs(pos_l=(0.1, 0.2, 0.3)))
    assert out[0] > row[0]                  # 命令更靠参考外侧 → 把臂拉过去
    assert np.allclose(out[7:10], row[7:10])  # 右臂本来对齐，保持不动
    assert info["pos_err_m"] == pytest.approx(0.1, abs=1e-3)


def test_row_falls_back_when_observation_far():
    row = _row()
    out, info = _track(row, _obs(pos_l=(1.5, 0.0, 0.0)))
    assert info["applied"] is False
    assert info["reason"] == "obs_too_far"
    assert np.allclose(out, row)            # 原样回放，不放大可疑信号
    assert 1.5 > FALLBACK_DIST_M          # 距离已超阈值，才轮到回退


def test_row_gain_zero_is_legacy_behaviour():
    row = _row(pos_l=(0.2, 0.2, 0.3))
    out, info = _track(row, _obs(pos_l=(0.1, 0.2, 0.3)), gain_pos=0.0, gain_rot=0.0)
    assert np.allclose(out, row)
    assert info["applied"] is False


def test_row_never_emits_nan_on_bad_obs():
    row = _row()
    obs = {"eef_pos": np.full((2, 3), np.nan, dtype=np.float32),
           "eef_quat": np.zeros((2, 4), dtype=np.float32)}
    out, info = _track(row, obs)
    assert np.all(np.isfinite(out))
    assert info["applied"] is False


def test_tracking_closes_error_on_plant():
    """合成"手臂"：每步只走命令与当前差的一半。有纠偏必须比无纠偏差得更快收敛。"""
    ref = np.zeros(3)
    start = np.array([0.3, 0.0, 0.0])

    def run(gain: float, steps: int = 12) -> float:
        pos = start.copy()
        for _ in range(steps):
            cmd = correct_pose(ref, pos, gain=gain, limit=MAX_CORR_POS_M)
            pos = pos + 0.5 * (cmd - pos)      # 一阶滞后对象
        return float(np.linalg.norm(pos - ref))

    assert run(0.6) < run(0.0)
    assert run(0.6) < 0.05


def test_deterministic():
    row = _row(pos_l=(0.15, 0.2, 0.3))
    a, _ = _track(row, _obs())
    b, _ = _track(row, _obs())
    assert np.array_equal(a, b)
