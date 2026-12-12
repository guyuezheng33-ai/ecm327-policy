"""有训练的提交策略：官方 ACT 基线检查点（checkpoint-40000），纯 CPU 推理。

与 `mean_policy.py` 的区别：不是回放一段录好的轨迹，而是每一步按当前观测（三路图像 + 77 维关节）
预测下一步动作。观测里有画面，底座随机 ±10 cm / ±10° 才有可能被策略自己纠正。

四个关键工程点，每个都有对应的实测依据（`docs/ACT_CPU_PROBE.md`）：
1. **归一化必须自己做。** `predict_action_chunk` 返回的是归一化空间的动作，不做反归一化会得到
   左臂 x = −0.887 m（真值 +0.355）。归一化统计量从检查点自带的
   `policy_preprocessor_step_3_normalizer_processor.safetensors` 读，全部 MEAN_STD。
2. **动作分块复用。** 一次前向出 100 步；每步都前向在 CPU 上是 45000 × 0.386 s ≈ 290 min，
   紧贴 300 min 上限。按 h=10 复用，实测前 10 步误差 0.0079 m vs 0.0075 m（几乎无损失），
   前向降到 4500 次 ≈ 30 min/集。h 可用 `ECM27_ACT_REUSE` 调。
3. **20 → 19 维。** 检查点输出 20 维 legacy（末 4 维是四个轮速），按官方 README 的换算：
   vx=(w1+w2+w3+w4)/4、vy=(−w1+w2−w3+w4)/4、wz=(−w1+w2+w3−w4)/4。
4. **夹爪直通。** 数据集里夹爪是 ±1、负=闭合，与官方 19 维约定一致，不需要改符号。
5. **底座偏移补偿（默认开，`ECM27_BASE_FIX=0` 可关）。** 动作是「根坐标系绝对末端位姿」，
   底座被重采样后同一组动作落到世界系会整体偏移，而根坐标系里补不回来。首帧观测的
   `eef_pos` 是世界轴坐标，用两臂位置对锚点模板做 2D 刚体配准即可精确反解 (dx,dy,dθ)，
   再把动作逆变换回当前底座。实测反解残差 0.000 mm、注入 ±10 cm/±10° 偏移还原误差
   ≤0.0012 mm；若底座没被偏移，补偿量恰为 0，是严格 no-op。门控见文件头常量。
6. **底盘钉死（默认开，`ECM27_BASE_PIN=0` 可关）。** 检查点给的底盘三通道是分布外的：把它的
   预测按 0.02 s 积分，一条 140 s 的演示会净漂 **3.13 m / 2.44 rad**（单通道 |v| 最大 0.75），
   而 227 条**成功**演示里底盘净位移中位 2.7 cm、最大 4.8 cm、|v| 最大 0.010——也就是说
   任务不需要底盘动，模型却会把它开走（官方把 vx/vy/wz 直接 `write_root_velocity_to_sim`，
   不是轮子软约束）。所以默认把 16:19 三通道置零：既对齐演示分布，也让第 5 点的首帧底座
   估计在整个 episode 内保持有效。

已知边界：检查点是在**底座完全不动**的演示上训的（227 条底座位姿 std 全 0），而评测每局
±0.10 m / ±10° 随机。第 5 点只把「几何对齐」这件事补上了，策略对偏移后画面的鲁棒性本身
没有被验证；第 6 点让底盘不动，是让「底座偏移」在全过程只有一个未知量。这两层都只有官方
评测能回答，本文件不做任何分数承诺。
"""

from __future__ import annotations

import math
import os
import sys
import time

import cv2
import grpc
import numpy as np
import torch
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient

CONTROL_DT_S = 0.02
IMG = 224
ARM_LIMIT = 10.0
BASE_LIMIT = 10.0

DEFAULT_CKPT = "/app/act_ckpt"
DEFAULT_REUSE = 10

# --- 时间预算（`ECM27_ACT_REUSE=auto`，默认 auto） -------------------------------
# 评测是「一个策略进程 + N 个并行 env」：每次 Step 要对所有 env 各出 1 条动作，
# 所以真正的成本 = 一次 forward(batch=N) / reuse。官方每局 900 s 仿真、墙钟上限 300 min，
# 即必须在 1/20 实时内跑完 45,000 个控制步。
# 本机实测（reuse=10、4 线程、F:\sea_data\ecm27_eval\latency_probe.json）：
#   N=1  forward 0.20 s → 每步 20 ms → 45,000 步 = 0.25 h（安全）
#   N=20 forward 2.93 s → 每步 293 ms → 45,000 步 = 3.66 h（只剩 1.37× 余量，慢一档就超）
# 所以默认按实测前向耗时自动抬高 reuse：把预计墙钟压到预算的 50% 以内。
# 机器够快时它停在 10（与原来完全一致），机器偏慢时它救的是整局被截断。
EPISODE_STEPS = 45000
BUDGET_S = 18000.0
BUDGET_SAFETY = 0.5
REUSE_MAX = 100


def budget_reuse(
    forward_s: float,
    steps: int = EPISODE_STEPS,
    budget_s: float = BUDGET_S,
    safety: float = BUDGET_SAFETY,
    lo: int = DEFAULT_REUSE,
    hi: int = REUSE_MAX,
) -> int:
    """按测到的单次前向耗时，算「不超时」所需的最小 reuse（越小越贴近闭环）。"""
    allow = max(budget_s * safety / max(steps, 1), 1e-6)
    return int(min(max(math.ceil(forward_s / allow), lo), hi))

# --- 底座偏移补偿（`ECM27_BASE_FIX`，默认开） ---------------------------------
# 官方每局把底座在锚点上随机重采样（chamber_service_task.py @ 2026-11-27）：
#   ROBOT_RESET_ANCHOR_POS=(0.40,-0.85,0.0)、ANCHOR_ORI yaw=pi/2
#   ROBOT_RESET_POS_DEV_X/Y=0.10、ROBOT_RESET_YAW_DEV=0.17453292519943295
# 而 227 条演示的底座位姿标准差全为 0（全部采在锚点上）。
# 动作是「根坐标系下的绝对末端位姿」，底座一平移/一转，同一组动作落到世界系就整体偏
# 同样的量 —— 这是策略自己看不到的系统性误差，画面里看得见但根坐标系里补不回来。
# 补偿办法：首帧观测的 eef_pos 是世界轴坐标，等于 R_base·p_root + t_base。
# 用两臂首帧位置对锚点模板做 2D 刚体配准，就能精确反解出 (dx,dy,dtheta)。
# 实测（F:\sea_data\ecm27_eval\base_offset_probe.py）：
#   - 用 lpose_abs/rpose_abs(根系) 对 eef_pos(世界) 反解演示底座 -> yaw=+90.000°、
#     xy=(0.4000,-0.8500)、残差 0.000 mm，证明世界系语义成立；
#   - 227 条首帧两臂位置离散度 0.00 mm，即反解噪声地板为 0；
#   - 注入已知 ±0.10 m / ±10° 偏移，还原误差中位 0.0012 mm、最大 0.0012 mm。
# 门控（不满足就完全不动，退化成原始 ACT）：配准残差 ≤2 cm、|d|≤0.15 m、
# |dtheta|≤0.20 rad、死区 2 mm / 0.1°。底座没偏时补偿量恰为 0，是严格的 no-op。
BASE_ANCHOR_XY = np.array([0.40, -0.85], dtype=np.float64)
BASE_ANCHOR_YAW = np.pi / 2.0
BASE_FIX_RESID_MAX = 0.02
BASE_FIX_XY_MAX = 0.15
BASE_FIX_YAW_MAX = 0.20
BASE_FIX_DEADBAND_M = 0.002
BASE_FIX_DEADBAND_RAD = 0.002
# 锚点下首帧两臂末端世界坐标（227 条演示的中位数，离散度 0.00 mm）
TEMPLATE_EEF_XY = np.array([[0.1010, -0.5007], [0.6990, -0.5007]], dtype=np.float64)

FIELD_SHAPES = {
    "first_person_camera_rgb": (np.uint8, (480, 640, 3)),
    "left_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "right_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "actions": (np.dtype("<f4"), (19,)),
    "joint_pos": (np.dtype("<f4"), (77,)),
    "joint_vel": (np.dtype("<f4"), (77,)),
    "eef_pos": (np.dtype("<f4"), (2, 3)),
    "eef_quat": (np.dtype("<f4"), (2, 4)),
    "gripper_pos": (np.dtype("<f4"), (2,)),
}


def decode(observation) -> dict:
    return {
        name: np.frombuffer(getattr(observation, name), dtype=dtype)
        .reshape(shape)
        .copy()
        for name, (dtype, shape) in FIELD_SHAPES.items()
    }


def wheels_to_base(a20: np.ndarray) -> np.ndarray:
    """20 维 legacy 的末 4 维（四轮轮速）折算成 19 维的 vx/vy/wz。

    公式以**评测端的执行代码**为准，不以 README 为准：README 给的是
    `vy=(-w1+w2-w3+w4)/4`、`wz=(-w1+w2+w3-w4)/4`，而 `robofinals/distributed/grpc_policy.py`
    （20 维分支）与 `GalbotBaseVelocityAction.apply_actions` 的轮速合成式互为逆，实际是
    `vy=(-w1+w2+w3-w4)/4`、`wz=(-w1+w2-w3+w4)/4`——即 README 把横向与转向两路写反了。
    执行端为准，这里按执行端写。底盘默认钉零（见 ACTRuntime.base_pin），此函数在不钉零时才起作用。
    """
    w1, w2, w3, w4 = a20[16], a20[17], a20[18], a20[19]
    out = np.asarray(a20[:19], dtype=np.float32).copy()
    out[16] = (w1 + w2 + w3 + w4) / 4.0
    out[17] = (-w1 + w2 + w3 - w4) / 4.0
    out[18] = (-w1 + w2 - w3 + w4) / 4.0
    return out


def sanitize(row: np.ndarray) -> np.ndarray:
    """裁剪到数值保护范围 + 四元数归一化；越界会被评测端判 INVALID_ARGUMENT。"""
    row = np.asarray(row, dtype=np.float32).copy()
    row[0:3] = np.clip(row[0:3], -ARM_LIMIT, ARM_LIMIT)
    row[7:10] = np.clip(row[7:10], -ARM_LIMIT, ARM_LIMIT)
    row[16:19] = np.clip(row[16:19], -BASE_LIMIT, BASE_LIMIT)
    for a, b in ((3, 7), (10, 14)):
        q = row[a:b].astype(np.float64)
        n = float(np.linalg.norm(q))
        row[a:b] = (q / n if n > 1e-6 else np.array([0, 0, 0, 1.0])).astype(np.float32)
    if not np.all(np.isfinite(row)):
        row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)
    return row


def _rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _kabsch2(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, float]:
    """2D 刚体配准 dst ≈ R(theta)·src + t。返回 (theta, t, 最大残差 m)。"""
    a = src - src.mean(axis=0)
    b = dst - dst.mean(axis=0)
    h = a.T @ b
    theta = float(np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1]))
    t = dst.mean(axis=0) - _rot2(theta) @ src.mean(axis=0)
    resid = float(np.abs(src @ _rot2(theta).T + t - dst).max())
    return theta, t, resid


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """四元数乘法，约定 [x,y,z,w]。"""
    ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _quat_z(angle: float) -> np.ndarray:
    return np.array(
        [0.0, 0.0, np.sin(angle / 2.0), np.cos(angle / 2.0)], dtype=np.float64
    )


def estimate_base_offset(eef_xy: np.ndarray) -> tuple[np.ndarray | None, float, float]:
    """从首帧两臂末端世界坐标反解底座偏移。

    返回 (d_xy, d_theta, resid)。门控不通过时 d_xy 为 None —— 调用方据此退化成原始行为。
    """
    xy = np.asarray(eef_xy, dtype=np.float64)[:, :2]
    if xy.shape != (2, 2) or not np.all(np.isfinite(xy)):
        return None, 0.0, float("inf")
    theta, t, resid = _kabsch2(TEMPLATE_EEF_XY, xy)
    # 配准给出的是世界系整体平移 t = t0 + d − Rz(dθ)·t0；底座位移要再减掉绕锚点旋转的项
    d = t - BASE_ANCHOR_XY + _rot2(theta) @ BASE_ANCHOR_XY
    if resid > BASE_FIX_RESID_MAX:
        return None, 0.0, resid  # 首帧位形与锚点模板对不上：可能有别的变动
    if float(np.linalg.norm(d)) > BASE_FIX_XY_MAX or abs(theta) > BASE_FIX_YAW_MAX:
        return None, 0.0, resid  # 超出官方抖动范围：宁可不补
    if (
        float(np.linalg.norm(d)) < BASE_FIX_DEADBAND_M
        and abs(theta) < BASE_FIX_DEADBAND_RAD
    ):
        return np.zeros(2), 0.0, resid  # 底座没偏，补偿量为 0（严格 no-op）
    return d, theta, resid


def apply_base_fix(row: np.ndarray, d: np.ndarray, d_theta: float) -> np.ndarray:
    """把「锚点下正确的根坐标系动作」换算成「当前底座下能落到同一世界位姿的动作」。

    世界位姿 W = R0·Rz(dθ)·p + t0 + d，要求等于锚点下的 R0·p* + t0，解出
        p = Rz(−dθ)·(p* − R0⁻¹·d)
    姿态与底盘速度同为根系量，左乘 Rz(−dθ) 即可；夹爪不受影响。
    """
    out = np.asarray(row, dtype=np.float32).copy()
    shift = _rot2(BASE_ANCHOR_YAW).T @ np.asarray(d, dtype=np.float64)
    rot_neg = _rot2(-d_theta)
    q_rot = _quat_z(-d_theta)
    for a in (0, 7):
        out[a : a + 2] = (rot_neg @ (out[a : a + 2] - shift)).astype(np.float32)
        out[a + 3 : a + 7] = _quat_mul(q_rot, out[a + 3 : a + 7]).astype(np.float32)
    out[16:18] = (rot_neg @ out[16:18].astype(np.float64)).astype(np.float32)
    return out


class ACTRuntime:
    """把检查点包装成「观测进、19 维动作出」，内部按环境维护动作分块。"""

    def __init__(
        self, ckpt: str = DEFAULT_CKPT, reuse: int | str = DEFAULT_REUSE, threads: int = 0
    ):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from safetensors.torch import load_file as st_load

        if threads > 0:
            torch.set_num_threads(threads)
        torch.set_grad_enabled(False)

        self.policy = ACTPolicy.from_pretrained(ckpt)
        self.policy.eval()
        self.policy.to("cpu")
        self.cfg = self.policy.config
        # reuse 可以是数字，也可以是 "auto"：auto 起手 10，之后按实测前向耗时只向上抬
        self.auto_reuse = isinstance(reuse, str) and reuse.strip().lower() in (
            "auto",
            "",
            "0",
        )
        self.reuse = DEFAULT_REUSE if self.auto_reuse else max(1, int(reuse))
        self.reuse_changes: list[tuple[int, int, float]] = []
        self.action_dim = int(self.cfg.output_features["action"].shape[0])

        stats_path = os.path.join(
            ckpt, "policy_preprocessor_step_3_normalizer_processor.safetensors"
        )
        stats = st_load(stats_path)
        self.st_mean = stats["observation.state.mean"].float()
        self.st_std = stats["observation.state.std"].float().clamp_min(1e-8)
        self.ac_mean = stats["action.mean"].float()
        self.ac_std = stats["action.std"].float().clamp_min(1e-8)
        self.img_keys = list(self.cfg.image_features)
        self.img_stats = {
            k: (stats[f"{k}.mean"].float(), stats[f"{k}.std"].float().clamp_min(1e-8))
            for k in self.img_keys
        }

        self.chunk: dict[int, np.ndarray] = {}
        self.ptr: dict[int, int] = {}
        self.calls = 0
        self.forward_s: list[float] = []

        # 底座偏移补偿：每个环境在 reset 后从首帧反解一次
        self.base_fix = os.environ.get("ECM27_BASE_FIX", "1") not in (
            "0",
            "off",
            "false",
            "False",
        )
        self.base_delta: dict[int, tuple[np.ndarray, float] | None] = {}
        self.base_tries: dict[int, int] = {}
        self.base_resid: dict[int, float] = {}
        self.base_applied = 0
        self.base_skipped = 0
        # 底盘钉死：检查点的底盘三通道是分布外噪声，默认置零（见模块 docstring 第 6 点）
        self.base_pin = os.environ.get("ECM27_BASE_PIN", "1") not in (
            "0",
            "off",
            "false",
            "False",
        )
        # 异常兜底：前向/解码出错时保持上一条命令，而不是把臂命令到根部
        self.last_row: dict[int, np.ndarray] = {}
        self.holds = 0

    # --- 观测 → 网络输入 -------------------------------------------------
    def _obs_tensor(self, obs: dict, key: str):
        if key == "observation.state":
            state = torch.from_numpy(obs["joint_pos"][None].astype(np.float32))
            return (state - self.st_mean) / self.st_std
        cam = key.split("observation.images.")[-1]
        frame = obs[cam]
        if frame.shape[0] != IMG or frame.shape[1] != IMG:
            frame = cv2.resize(frame, (IMG, IMG), interpolation=cv2.INTER_AREA)
        # 观测里已经是 RGB，不需要像离线探针那样从 BGR 翻转
        x = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
        m, s = self.img_stats[key]
        return (x[None] - m) / s

    def _forward(self, obs_list: list[dict]) -> list[np.ndarray]:
        keys = ["observation.state"] + list(self.img_keys)
        t0 = time.perf_counter()
        batch = {
            k: torch.cat([self._obs_tensor(o, k) for o in obs_list], dim=0)
            for k in keys
        }
        raw = self.policy.predict_action_chunk(batch)  # [B, chunk, 20]，归一化空间
        elapsed = time.perf_counter() - t0
        self.forward_s.append(elapsed)
        self.calls += 1
        self._adapt_reuse(elapsed)
        acts = raw.float() * self.ac_std + self.ac_mean  # 反归一化
        return [acts[i].cpu().numpy().astype(np.float32) for i in range(acts.shape[0])]

    def _adapt_reuse(self, elapsed: float) -> None:
        """auto 模式：前向太慢就把 reuse 抬到「墙钟预算 50%」以内；只升不降，避免抖动。"""
        if not self.auto_reuse:
            return
        cap = min(REUSE_MAX, int(self.cfg.chunk_size))
        need = budget_reuse(elapsed, hi=cap)
        if need > self.reuse:
            self.reuse_changes.append((self.reuse, need, round(elapsed, 4)))
            print(
                f"[act-policy] reuse {self.reuse} -> {need}"
                f" (forward {elapsed * 1000:.0f} ms, cap {cap})",
                flush=True,
            )
            self.reuse = need

    # --- 对外接口 --------------------------------------------------------
    def reset(self, env_index: int) -> None:
        self.chunk.pop(env_index, None)
        self.ptr.pop(env_index, None)
        self.base_delta.pop(env_index, None)
        self.base_tries.pop(env_index, None)
        self.base_resid.pop(env_index, None)

    def _ensure_base_delta(self, env_index: int, obs: dict) -> None:
        """reset 后第一次拿到有效首帧时反解一次；门控不过就记为 None 并重试（最多 3 次）。

        重试是必要的：episode 结束那一帧可能被重复使用（先 act 再收到 FAILED_PRECONDITION），
        那一帧是旧 episode 的末态，配准残差会很大而被拒；下一次拿到真正的 reset 帧再解。
        """
        if not self.base_fix or env_index in self.base_delta:
            return
        eef = obs.get("eef_pos")
        if eef is None:
            self.base_delta[env_index] = (
                None  # 观测里没有 eef_pos（离线自检/退化环境）：不补
            )
            self.base_skipped += 1
            return
        if self.base_tries.get(env_index, 0) >= 3:
            self.base_delta[env_index] = None
            self.base_skipped += 1
            return
        self.base_tries[env_index] = self.base_tries.get(env_index, 0) + 1
        d, theta, resid = estimate_base_offset(eef)
        self.base_resid[env_index] = resid
        if d is None:
            return
        self.base_delta[env_index] = (d, theta)
        if float(np.linalg.norm(d)) > 1e-9 or abs(theta) > 1e-9:
            self.base_applied += 1

    def act(self, observations: list[dict]) -> np.ndarray:
        pending = [
            i
            for i in range(len(observations))
            if i not in self.chunk
            or self.ptr.get(i, 0) >= min(self.reuse, len(self.chunk[i]))
        ]
        if pending:
            try:
                chunks = self._forward([observations[i] for i in pending])
            except Exception as error:  # noqa: BLE001 — 一次前向失败不该终止整局
                print(f"[act-policy] forward failed: {error!r}", flush=True)
                chunks = None
            if chunks is not None:
                for i, ch in zip(pending, chunks):
                    self.chunk[i] = ch
                    self.ptr[i] = 0

        rows = []
        for i in range(len(observations)):
            self._ensure_base_delta(i, observations[i])
            p = self.ptr.get(i, 0)
            try:
                row = self.chunk[i][min(p, len(self.chunk[i]) - 1)]
                self.ptr[i] = p + 1
                row19 = wheels_to_base(row)
            except Exception:  # noqa: BLE001 — 任何异常都不该让整局丢分
                rows.append(self._hold(i))
                continue
            if not np.all(np.isfinite(row19)):
                rows.append(self._hold(i))  # 宁可保持上一条命令，也不发 0（0 会把臂驱向根部）
                continue
            if self.base_pin:
                # 演示里底盘净位移中位 2.7 cm、|v| 最大 0.010；检查点会把它开走 3.13 m。
                # 直接置零：与成功演示的分布一致，也让首帧底座估计在整个 episode 内有效。
                row19[16:19] = 0.0
            delta = self.base_delta.get(i)
            if delta is not None:
                row19 = apply_base_fix(row19, *delta)
            out = sanitize(row19)
            self.last_row[i] = out
            rows.append(out)
        return np.stack(rows, axis=0)

    def _hold(self, env_index: int) -> np.ndarray:
        """上一次成功发出的命令；没有则用静止姿态（夹爪张开、四元数单位）。"""
        self.holds += 1
        held = self.last_row.get(env_index)
        if held is not None:
            return held
        row = np.zeros(19, dtype=np.float32)
        row[3] = 1.0
        row[10] = 1.0
        return row

    def timing(self) -> dict:
        if not self.forward_s:
            return {}
        a = np.array(self.forward_s)
        out = {
            "forwards": int(self.calls),
            "median_ms": round(float(np.median(a)) * 1000, 1),
            "p90_ms": round(float(np.percentile(a, 90)) * 1000, 1),
        }
        if self.base_fix:
            out["base_fix_applied"] = self.base_applied
            out["base_fix_skipped"] = self.base_skipped
            est = [v for v in self.base_delta.values() if v is not None]
            if est:
                out["base_fix_mm"] = round(
                    float(np.median([float(np.linalg.norm(d)) for d, _ in est])) * 1000,
                    1,
                )
                out["base_fix_deg"] = round(
                    float(np.degrees(np.median([th for _, th in est]))), 2
                )
        out["base_pin"] = self.base_pin
        if self.auto_reuse:
            out["reuse"] = self.reuse
            out["reuse_changes"] = len(self.reuse_changes)
        if self.holds:
            out["holds"] = self.holds
        return out


def main() -> int:
    ckpt = os.environ.get("ECM27_ACT_CKPT", DEFAULT_CKPT)
    reuse_env = os.environ.get("ECM27_ACT_REUSE", "auto").strip()
    reuse: int | str = reuse_env if reuse_env.lower() in ("auto", "") else int(reuse_env)
    threads = int(os.environ.get("ECM27_ACT_THREADS", "0"))
    endpoint = os.environ.get("ECM27_EVAL_ENDPOINT")
    if not endpoint:
        print(
            "[act-policy] ECM27_EVAL_ENDPOINT is not set: the evaluator must pass the"
            " simulator host:port (e.g. -e ECM27_EVAL_ENDPOINT=simulator:50000)",
            flush=True,
        )
        return 2
    timeout = 300 * 60

    runtime = ACTRuntime(ckpt, reuse, threads)
    print(
        f"[act-policy] endpoint={endpoint} ckpt={ckpt} reuse={reuse}"
        f" chunk={runtime.cfg.chunk_size} action_dim={runtime.action_dim}"
        f" base_fix={runtime.base_fix}"
        f" base_pin={runtime.base_pin}"
        f" cameras={[k.split('.')[-1] for k in runtime.img_keys]}",
        flush=True,
    )

    channel = grpc.insecure_channel(
        endpoint, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)]
    )
    grpc.channel_ready_future(channel).result(timeout=timeout)
    client = PolicyClient(channel)

    transition = client.get_observation(pb.Empty(), timeout=timeout)
    n_env = len(transition.terminated)
    print(f"[act-policy] n_envs={n_env}", flush=True)
    for i in range(n_env):
        runtime.reset(i)

    step = 0
    while True:
        for i, (term, trunc) in enumerate(
            zip(transition.terminated, transition.truncated)
        ):
            if term or trunc:
                runtime.reset(i)
        actions = runtime.act([decode(o) for o in transition.observations])
        request = pb.ActionBatch(actions=[pb.Action(values=row) for row in actions])
        try:
            transition = client.step(request, timeout=timeout)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                # 不重发 Step（动作可能已经生效），只重读取一次观测再继续；仍失败才退出。
                print(
                    f"[act-policy] rpc error: {error.code()} {error.details()}",
                    flush=True,
                )
                recovered = None
                for attempt in range(3):
                    time.sleep(2.0 * (attempt + 1))
                    try:
                        recovered = client.get_observation(pb.Empty(), timeout=timeout)
                        break
                    except grpc.RpcError as retry_error:
                        print(
                            f"[act-policy] observe retry {attempt + 1} failed:"
                            f" {retry_error.code()}",
                            flush=True,
                        )
                if recovered is None:
                    print("[act-policy] giving up after retries", flush=True)
                    break
                transition = recovered
                step += 1
                continue
            transition = client.get_observation(pb.Empty(), timeout=timeout)
        step += 1
        alive = sum(
            1
            for t, r in zip(transition.terminated, transition.truncated)
            if not (t or r)
        )
        if alive == 0:
            print(f"[act-policy] all episodes finished at step={step}", flush=True)
            break
        if step % 500 == 0:
            print(
                f"[act-policy] step={step} alive={alive} timing={runtime.timing()}",
                flush=True,
            )
    print(f"[act-policy] done steps={step} timing={runtime.timing()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
