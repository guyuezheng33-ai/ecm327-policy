"""act_policy 的纯函数与分块复用逻辑测试。

torch / cv2 / lerobot 只在镜像里有，本仓库的 CI 只装 grpc+numpy，
所以整份文件在缺依赖时整体跳过（`importorskip`），不让它拖垮基础测试。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from policy.act_policy import (
    BASE_ANCHOR_XY,
    BASE_ANCHOR_YAW,
    TEMPLATE_EEF_XY,
    ACTRuntime,
    apply_base_fix,
    estimate_base_offset,
    sanitize,
    wheels_to_base,
)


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
    a20[16:20] = [-1.0, 1.0, 1.0, -1.0]  # 官方轮速合成里的纯横移
    out = wheels_to_base(a20)
    assert out[16] == pytest.approx(0.0)
    assert out[17] == pytest.approx(1.0)
    assert out[18] == pytest.approx(0.0)

    a20[16:20] = [1.0, -1.0, 1.0, -1.0]  # 纯自转
    out = wheels_to_base(a20)
    assert out[16] == pytest.approx(0.0)
    assert out[17] == pytest.approx(0.0)
    assert out[18] == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "vx,vy,wz",
    [(0.2, 0.0, 0.0), (0.0, -0.3, 0.0), (0.0, 0.0, 0.5), (0.12, 0.07, -0.21)],
)
def test_wheels_to_base_inverts_the_official_wheel_mapping(vx, vy, wz):
    # 官方 GalbotBaseVelocityAction：w = (vx-vy-wz, vx+vy+wz, vx+vy-wz, vx-vy+wz)
    a20 = np.zeros(20, dtype=np.float32)
    a20[16:20] = [vx - vy - wz, vx + vy + wz, vx + vy - wz, vx - vy + wz]
    out = wheels_to_base(a20)
    assert out[16] == pytest.approx(vx, abs=1e-6)
    assert out[17] == pytest.approx(vy, abs=1e-6)
    assert out[18] == pytest.approx(wz, abs=1e-6)


def test_sanitize_clips_and_normalizes_quaternion():
    row = np.zeros(19, dtype=np.float32)
    row[0:3] = [99.0, -99.0, 5.0]
    row[3:7] = [0.0, 0.0, 0.0, 2.0]  # 未归一化
    row[7:10] = [0.5, 0.5, 0.5]
    row[10:14] = [0.0, 0.0, 0.0, 0.0]  # 零四元数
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


def _bare_runtime(reuse: int, base_fix: bool = False, base_pin: bool = False):
    """不加载权重的运行时：只测分块复用与 20→19 的记账。"""
    rt = ACTRuntime.__new__(ACTRuntime)
    rt.reuse = reuse
    rt.chunk = {}
    rt.ptr = {}
    rt.calls = 0
    rt.forward_s = []
    rt.counter = [0]
    rt.base_fix = base_fix
    rt.base_pin = base_pin
    rt.base_delta = {}
    rt.base_tries = {}
    rt.base_resid = {}
    rt.base_applied = 0
    rt.base_skipped = 0
    rt.last_row = {}
    rt.holds = 0

    def fake_forward(obs_list):
        rt.counter[0] += 1
        base = float(rt.counter[0]) * 0.01
        out = []
        for _ in obs_list:
            ch = np.tile(np.arange(20, dtype=np.float32) * base, (100, 1))
            out.append(ch)
        return out

    rt._forward = fake_forward  # type: ignore[assignment]
    return rt


def test_reuse_limits_forwards():
    rt = _bare_runtime(reuse=3)
    for _ in range(10):
        row = rt.act([{"dummy": 1}])[0]
        assert row.shape == (19,)
    assert rt.counter[0] == 4  # 每 3 步一次前向，第 10 步重新起块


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


# --- 底盘钉死 ----------------------------------------------------------------


def test_base_pin_zeroes_base_channels():
    rt = _bare_runtime(reuse=5, base_pin=True)
    rows = rt.act([{"dummy": 1}])
    assert np.all(rows[:, 16:19] == 0.0)
    assert rt.base_pin is True


def test_base_pin_off_passes_base_channels():
    rt = _bare_runtime(reuse=5)
    rows = rt.act([{"dummy": 1}])
    assert np.any(rows[:, 16:19] != 0.0)
    assert rt.base_pin is False


def test_base_pin_and_fix_compose():
    # 底盘置零后做过底座旋转补偿，仍然必须是零（旋转零向量还是零）
    rt = _bare_runtime(reuse=5, base_fix=True, base_pin=True)
    row = rt.act([{"eef_pos": np.asarray(TEMPLATE_EEF_XY, dtype=np.float32)}])[0]
    assert np.all(row[16:19] == 0.0)
    assert np.all(np.isfinite(row))


def test_nonfinite_chunk_holds_instead_of_zeroing():
    # 发 NaN 时绝不能把臂命令到根部（0,0,0 在机器人身体里）；必须保持上一条命令
    rt = _bare_runtime(reuse=1)
    good = rt.act([{"dummy": 1}])[0]
    assert np.all(np.isfinite(good))

    def nan_forward(obs_list):
        rt.counter[0] += 1
        return [np.full((100, 20), np.nan, dtype=np.float32) for _ in obs_list]

    rt._forward = nan_forward  # type: ignore[assignment]
    held = rt.act([{"dummy": 1}])[0]
    assert np.array_equal(held, good)
    assert rt.holds == 1


def test_hold_without_history_is_a_static_legal_row():
    rt = _bare_runtime(reuse=1)

    def explode(obs_list):
        raise RuntimeError("forward blew up")

    rt._forward = explode  # type: ignore[assignment]
    row = rt.act([{"dummy": 1}])[0]
    assert np.all(row[0:3] == 0.0) and np.all(row[7:10] == 0.0)
    assert np.allclose(row[3:7], [1, 0, 0, 0]) and np.allclose(row[10:14], [1, 0, 0, 0])
    assert np.all(row[16:19] == 0.0)
    assert rt.holds == 1


# --- 底座偏移补偿 ------------------------------------------------------------


def _rot(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def _rotz3(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _quat_to_mat(q) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _world_from_root(p_root: np.ndarray, d: np.ndarray, d_theta: float) -> np.ndarray:
    """锚点根坐标系位置 -> 当前底座下的世界位置（官方语义 W = R(θ0+dθ)p + t0 + d）。"""
    return _rot(BASE_ANCHOR_YAW + d_theta) @ p_root + BASE_ANCHOR_XY + d


def _shifted_world(
    anchor_world: np.ndarray, d: np.ndarray, d_theta: float
) -> np.ndarray:
    """锚点下看到的世界位置 -> 底座被平移/转之后看到的世界位置（同一组根坐标系位形）。"""
    return _rot(d_theta) @ (anchor_world - BASE_ANCHOR_XY) + BASE_ANCHOR_XY + d


def _fake_obs(eef_xy: np.ndarray) -> dict:
    eef = np.zeros((2, 3), dtype=np.float32)
    eef[:, :2] = np.asarray(eef_xy, dtype=np.float32)
    eef[:, 2] = 0.989
    return {"eef_pos": eef}


def test_estimate_zero_at_anchor():
    d, theta, resid = estimate_base_offset(TEMPLATE_EEF_XY)
    assert d is not None
    assert np.linalg.norm(d) == pytest.approx(0.0, abs=1e-9)
    assert theta == pytest.approx(0.0, abs=1e-9)
    assert resid == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    "dx,dy,deg",
    [
        (0.08, -0.06, 8.0),
        (-0.10, 0.10, -10.0),
        (0.03, 0.02, 1.5),
        (0.0, 0.0, -9.9),
    ],
)
def test_estimate_recovers_injected_shift(dx, dy, deg):
    d_true = np.array([dx, dy])
    th_true = np.radians(deg)
    observed = np.stack([_shifted_world(q, d_true, th_true) for q in TEMPLATE_EEF_XY])
    d, theta, resid = estimate_base_offset(observed)
    assert d is not None
    assert np.allclose(d, d_true, atol=1e-9)
    assert theta == pytest.approx(th_true, abs=1e-9)
    assert resid == pytest.approx(0.0, abs=1e-9)


def test_estimate_rejects_non_rigid_pose():
    # 两臂挤到一起：任何刚体变换都对不上模板 → 必须放弃补偿
    d, _, resid = estimate_base_offset(np.array([[0.30, -0.60], [0.32, -0.61]]))
    assert d is None
    assert resid > 0.02


def test_estimate_rejects_out_of_range_shift():
    # 刚体但幅度 0.4 m，超出官方抖动范围 → 不补（防止把别的异常当底座偏移）
    d, _, _ = estimate_base_offset(TEMPLATE_EEF_XY + np.array([0.40, 0.0]))
    assert d is None


def test_apply_base_fix_preserves_world_pose():
    rng = np.random.default_rng(7)
    for _ in range(50):
        row = np.zeros(19, dtype=np.float64)
        row[0:3] = rng.uniform(-0.4, 0.4, 3) + np.array([0.35, 0.30, 0.99])
        row[7:10] = rng.uniform(-0.4, 0.4, 3) + np.array([0.35, -0.30, 0.99])
        q = rng.normal(size=4)
        row[3:7] = q / np.linalg.norm(q)
        q = rng.normal(size=4)
        row[10:14] = q / np.linalg.norm(q)
        row[16:19] = rng.uniform(-1, 1, 3)

        d = rng.uniform(-0.10, 0.10, 2)
        th = float(rng.uniform(-0.1745, 0.1745))
        fixed = apply_base_fix(row, d, th)

        for a in (0, 7):
            want = _world_from_root(
                row[a : a + 2], np.zeros(2), 0.0
            )  # 锚点下的世界位置
            got = _world_from_root(fixed[a : a + 2], d, th)  # 补偿后应落到同一世界位置
            assert np.allclose(got, want, atol=1e-6)
            want_r = _rotz3(BASE_ANCHOR_YAW) @ _quat_to_mat(row[a + 3 : a + 7])
            got_r = (
                _rotz3(BASE_ANCHOR_YAW)
                @ _rotz3(th)
                @ _quat_to_mat(fixed[a + 3 : a + 7])
            )
            assert np.allclose(got_r, want_r, atol=1e-6)
        # 底盘速度同样只是旋转
        assert np.allclose(fixed[16:18], _rot(-th) @ row[16:18], atol=1e-6)
        # 夹爪不动
        assert fixed[14] == pytest.approx(row[14]) and fixed[15] == pytest.approx(
            row[15]
        )


def test_apply_base_fix_noop_for_zero():
    row = np.arange(19, dtype=np.float64) / 10.0
    row[3:7] = [0, 0, 0, 1]
    row[10:14] = [0, 0, 0, 1]
    out = apply_base_fix(row, np.zeros(2), 0.0)
    assert np.allclose(out, row, atol=1e-6)


def test_runtime_skips_fix_when_first_frame_is_terminal():
    """episode 结束那一帧被重复使用时配准会失败；下一次拿到真 reset 帧必须补上。"""
    rt = _bare_runtime(reuse=5, base_fix=True)
    d_true = np.array([0.06, -0.04])
    th = np.radians(5.0)
    shifted = np.stack([_shifted_world(q, d_true, th) for q in TEMPLATE_EEF_XY])

    rt.act([_fake_obs(np.array([[0.30, -0.60], [0.32, -0.61]]))])  # 末态帧：拒绝
    assert rt.base_delta.get(0) is None
    rt.act([_fake_obs(shifted)])  # 真首帧：反解成功
    d, theta = rt.base_delta[0]
    assert np.allclose(d, d_true, atol=1e-6) and theta == pytest.approx(th, abs=1e-6)
    assert rt.base_applied == 1
    rt.reset(0)
    assert 0 not in rt.base_delta


def test_budget_reuse_clamps_and_scales():
    """auto reuse：快机器停在 10，慢机器按墙钟预算往上抬，且不超过 chunk 上限。"""
    from policy.act_policy import REUSE_MAX, budget_reuse

    assert budget_reuse(0.20) == 10          # 0.2 s/次 → 刚好 20 ms/步，不动
    assert budget_reuse(0.001) == 10         # 极快也不低于 10
    assert budget_reuse(2.93) == 15          # 20 env 实测值 → 抬到 15（3.66 h → 2.44 h）
    assert budget_reuse(10.0) == 50
    assert budget_reuse(1e3) == REUSE_MAX    # 再慢也封顶
    assert budget_reuse(2.93, hi=20) == 15   # 与 chunk 上限取小
    assert budget_reuse(50.0, hi=20) == 20
