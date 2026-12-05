"""act_policy 的纯函数与分块复用逻辑测试。

torch / cv2 / lerobot 只在镜像里有，本仓库的 CI 只装 grpc+numpy，
所以整份文件在缺依赖时整体跳过（`importorskip`），不让它拖垮基础测试。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from policy.act_policy import ACTRuntime, sanitize, wheels_to_base


def test_wheels_to_base_forward():
    a20 = np.zeros(20, dtype=np.float32)
    a20[16:20] = [1.0, 1.0, 1.0, 1.0]
    out = wheels_to_base(a20)
    assert out.shape == (19,)
    assert out[16] == pytest.approx(1.0)
    assert out[17] == pytest.approx(0.0)
    assert out[18] == pytest.approx(0.0)


def test_wheels_to_base_lateral_and_yaw():
    a20 = np.zeros(20, dtype=np.float32)
    a20[16:20] = [1.0, -1.0, 1.0, -1.0]      # 左右反向 → 纯横移
    out = wheels_to_base(a20)
    assert out[16] == pytest.approx(0.0)
    assert out[17] == pytest.approx(-1.0)
    assert out[18] == pytest.approx(0.0)

    a20[16:20] = [-1.0, 1.0, 1.0, -1.0]      # 对角反向 → 纯自转
    out = wheels_to_base(a20)
    assert out[16] == pytest.approx(0.0)
    assert out[17] == pytest.approx(0.0)
    assert out[18] == pytest.approx(1.0)


def test_sanitize_clips_and_normalizes_quaternion():
    row = np.zeros(19, dtype=np.float32)
    row[0:3] = [99.0, -99.0, 5.0]
    row[3:7] = [0.0, 0.0, 0.0, 2.0]           # 未归一化
    row[7:10] = [0.5, 0.5, 0.5]
    row[10:14] = [0.0, 0.0, 0.0, 0.0]         # 零四元数
    row[16:19] = [50.0, 0.0, -50.0]
    out = sanitize(row)
    assert out.shape == (19,)
    assert out[0] == pytest.approx(10.0) and out[1] == pytest.approx(-10.0)
    assert np.linalg.norm(out[3:7]) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(out[10:14], [0.0, 0.0, 0.0, 1.0])
    assert out[16] == pytest.approx(10.0) and out[18] == pytest.approx(-10.0)
    assert np.all(np.isfinite(out))


def test_sanitize_kills_nan():
    row = np.full(19, np.nan, dtype=np.float32)
    out = sanitize(row)
    assert np.all(np.isfinite(out))


def _bare_runtime(reuse: int):
    """不加载权重的运行时：只测分块复用与 20→19 的记账。"""
    rt = ACTRuntime.__new__(ACTRuntime)
    rt.reuse = reuse
    rt.chunk = {}
    rt.ptr = {}
    rt.calls = 0
    rt.forward_s = []
    rt.counter = [0]

    def fake_forward(obs_list):
        rt.counter[0] += 1
        base = float(rt.counter[0]) * 0.01
        out = []
        for _ in obs_list:
            ch = np.tile(np.arange(20, dtype=np.float32) * base, (100, 1))
            out.append(ch)
        return out

    rt._forward = fake_forward            # type: ignore[assignment]
    return rt


def test_reuse_limits_forwards():
    rt = _bare_runtime(reuse=3)
    for _ in range(10):
        row = rt.act([{"dummy": 1}])[0]
        assert row.shape == (19,)
    assert rt.counter[0] == 4             # 每 3 步一次前向，第 10 步重新起块


def test_reset_drops_chunk():
    rt = _bare_runtime(reuse=5)
    rt.act([{"dummy": 1}])
    rt.act([{"dummy": 1}])
    assert rt.counter[0] == 1
    rt.reset(0)
    rt.act([{"dummy": 1}])
    assert rt.counter[0] == 2


def test_batch_envs_share_one_forward():
    rt = _bare_runtime(reuse=5)
    rows = rt.act([{"dummy": 1}, {"dummy": 2}])
    assert rows.shape == (2, 19)
    assert rt.counter[0] == 1
