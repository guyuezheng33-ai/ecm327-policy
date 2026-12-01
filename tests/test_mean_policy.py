"""提交入口本身的行为测试（不只测数学工具）。

要钉住的是"发出去的 19 维动作不会违规"：
- 轨迹按 `duration/0.02` 铺满，索引单调、末步落在末帧；
- 每 arm 位置/四元数/底盘都不越界，四元数永远是单位长度；
- 每个环境各自计数，`reset` 只影响自己；
- 位姿纠偏默认**关闭**（`track=False` 时输出与纯回放逐位相等），显式开启后才生效且被上限卡住。
"""

from __future__ import annotations

import numpy as np
import pytest

from policy.mean_policy import ARM_LIMIT, CONTROL_DT_S, MeanTrajectoryPolicy
from policy.tracking import MAX_CORR_POS_M


def _npz(tmp_path, n=40, duration=1.0, wild=True):
    traj = np.zeros((n, 19), dtype=np.float32)
    for i in range(n):
        traj[i, 0:3] = [i * 0.01, -i * 0.02, 0.3]
        traj[i, 3:7] = [1.0, 0.0, 0.0, 0.0]
        traj[i, 7:10] = [-i * 0.01, 0.05, 0.3]
        traj[i, 10:14] = [1.0, 0.0, 0.0, 0.0]
    if wild:                     # 故意塞越界与非单位四元数，检验出口限位
        traj[5, 0] = 99.0
        traj[5, 16:19] = [40.0, -40.0, 40.0]
        traj[6, 3:7] = [0.0, 0.0, 0.5, 0.5]
        traj[7, 3:7] = [0.0, 0.0, 0.0, 0.0]
    path = tmp_path / "mean_traj.npz"
    np.savez(path, traj=traj, n_episodes=np.array([1]), n_steps=np.array([n]),
             duration_s=np.array([duration]))
    return str(path)


def _obs(pos_l=(0.0, 0.0, 0.3), pos_r=(0.0, 0.0, 0.3)):
    return {"eef_pos": np.asarray([pos_l, pos_r], dtype=np.float32),
            "eef_quat": np.asarray([[1.0, 0, 0, 0], [1.0, 0, 0, 0]], dtype=np.float32)}


def test_total_steps_follows_official_control_dt(tmp_path):
    p = MeanTrajectoryPolicy(_npz(tmp_path, duration=1.5))
    assert p.total_steps == round(1.5 / CONTROL_DT_S)
    assert p.playback_s == pytest.approx(p.total_steps * CONTROL_DT_S)


def test_index_monotonic_and_ends_on_last_frame(tmp_path):
    p = MeanTrajectoryPolicy(_npz(tmp_path))
    idx = [min(int(k * p.n / p.total_steps), p.n - 1) for k in range(p.total_steps)]
    assert idx == sorted(idx)
    assert idx[-1] == p.n - 1


def test_every_row_is_within_limits(tmp_path):
    p = MeanTrajectoryPolicy(_npz(tmp_path))
    for k in range(p.total_steps):
        row = p._row(k)
        assert np.all(np.abs(row[0:3]) <= ARM_LIMIT)
        assert np.all(np.abs(row[7:10]) <= ARM_LIMIT)
        assert np.all(np.abs(row[16:19]) <= ARM_LIMIT)
        assert row.shape == (19,)


def test_quaternion_is_always_unit(tmp_path):
    p = MeanTrajectoryPolicy(_npz(tmp_path))
    for k in range(p.total_steps):
        row = p._row(k)
        for a, b in ((3, 7), (10, 14)):
            assert float(np.linalg.norm(row[a:b])) == pytest.approx(1.0, abs=1e-5)


def test_each_env_counts_independently_and_reset_is_local(tmp_path):
    p = MeanTrajectoryPolicy(_npz(tmp_path))
    obs = [_obs(), _obs()]
    p.act(obs)
    p.act(obs)
    assert p.step == {0: 2, 1: 2}
    p.reset(1)
    p.act(obs)
    assert p.step == {0: 3, 1: 1}


def test_track_off_is_bitwise_replay(tmp_path):
    """默认关闭：离谱观测不能让输出偏离纯回放一个 bit。"""
    path = _npz(tmp_path)
    p = MeanTrajectoryPolicy(path)
    assert p.track is False
    far = p.act([_obs(pos_l=(5.0, 5.0, 5.0))])[0]
    near = MeanTrajectoryPolicy(path).act([_obs()])[0]
    assert np.array_equal(far, near)


def test_track_on_correction_is_bounded(tmp_path):
    p = MeanTrajectoryPolicy(_npz(tmp_path), track=True)
    base = MeanTrajectoryPolicy(_npz(tmp_path))
    row = p.act([_obs(pos_l=(1.0, 0.0, 0.3), pos_r=(0.0, 0.0, 0.3))])[0]
    ref = base.act([_obs()])[0]
    delta = np.max(np.abs(row[0:3] - ref[0:3]))
    # 1 m 误差经 0.6 增益 = 0.6，被上限 0.15 截断
    assert 0.0 < delta <= MAX_CORR_POS_M + 1e-5
    assert p.track_info["applied"] is True
