"""pick_demo 的三个可验证点：重采样铺满整条、pool 过滤、medoid 选的是离均值最近的那条。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from policy.pick_demo import medoid, pool_names, resample


def test_resample_stretches_whole_sequence():
    a = np.stack([np.arange(10), np.arange(10) * 2], axis=1).astype(float)
    out = resample(a, 5)
    assert out.shape == (5, 2)
    np.testing.assert_allclose(out[0], a[0])
    np.testing.assert_allclose(out[-1], a[-1])
    # 单调输入必须保持单调：只取开头会让末步落不到 a[-1] 上
    assert np.all(np.diff(out[:, 0]) > 0)


def test_pool_names_reads_card_picked(tmp_path: Path):
    card = {"picked": [{"episode": "batch1/EpA"}, {"episode": "batch3/EpB"}]}
    p = tmp_path / "rx_card.json"
    p.write_text(json.dumps(card), encoding="utf-8")
    assert pool_names(str(p)) == {"EpA", "EpB"}
    assert pool_names("") is None


def test_medoid_picks_closest_to_mean():
    # 均值被 9 和 -1 拉成 8/3，最近的仍是 0 那条（索引 2）
    stack = np.array([[9.0, 9.0, 9.0], [-1.0, -1.0, -1.0], [0.0, 0.0, 0.0]])
    assert medoid(stack) == 2
