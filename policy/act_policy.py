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

已知边界：检查点是在**底座完全不动**的演示上训的（227 条底座位姿 std 全 0），而评测每局
±0.10 m / ±10° 随机。这条路能不能扛住分布外抖动，只有官方评测能回答；本文件不做任何分数承诺。
"""

from __future__ import annotations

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
    return {name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy()
            for name, (dtype, shape) in FIELD_SHAPES.items()}


def wheels_to_base(a20: np.ndarray) -> np.ndarray:
    """20 维 legacy 的末 4 维（四轮轮速）折算成 19 维的 vx/vy/wz。"""
    w1, w2, w3, w4 = a20[16], a20[17], a20[18], a20[19]
    out = np.asarray(a20[:19], dtype=np.float32).copy()
    out[16] = (w1 + w2 + w3 + w4) / 4.0
    out[17] = (-w1 + w2 - w3 + w4) / 4.0
    out[18] = (-w1 + w2 + w3 - w4) / 4.0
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


class ACTRuntime:
    """把检查点包装成「观测进、19 维动作出」，内部按环境维护动作分块。"""

    def __init__(self, ckpt: str = DEFAULT_CKPT, reuse: int = DEFAULT_REUSE, threads: int = 0):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from safetensors.torch import load_file as st_load

        if threads > 0:
            torch.set_num_threads(threads)
        torch.set_grad_enabled(False)

        self.policy = ACTPolicy.from_pretrained(ckpt)
        self.policy.eval()
        self.policy.to("cpu")
        self.cfg = self.policy.config
        self.reuse = max(1, int(reuse))
        self.action_dim = int(self.cfg.output_features["action"].shape[0])

        stats_path = os.path.join(ckpt, "policy_preprocessor_step_3_normalizer_processor.safetensors")
        stats = st_load(stats_path)
        self.st_mean = stats["observation.state.mean"].float()
        self.st_std = stats["observation.state.std"].float().clamp_min(1e-8)
        self.ac_mean = stats["action.mean"].float()
        self.ac_std = stats["action.std"].float().clamp_min(1e-8)
        self.img_keys = list(self.cfg.image_features)
        self.img_stats = {k: (stats[f"{k}.mean"].float(), stats[f"{k}.std"].float().clamp_min(1e-8))
                          for k in self.img_keys}

        self.chunk: dict[int, np.ndarray] = {}
        self.ptr: dict[int, int] = {}
        self.calls = 0
        self.forward_s: list[float] = []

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
        batch = {k: torch.cat([self._obs_tensor(o, k) for o in obs_list], dim=0) for k in keys}
        t0 = time.perf_counter()
        raw = self.policy.predict_action_chunk(batch)          # [B, chunk, 20]，归一化空间
        self.forward_s.append(time.perf_counter() - t0)
        self.calls += 1
        acts = raw.float() * self.ac_std + self.ac_mean          # 反归一化
        return [acts[i].cpu().numpy().astype(np.float32) for i in range(acts.shape[0])]

    # --- 对外接口 --------------------------------------------------------
    def reset(self, env_index: int) -> None:
        self.chunk.pop(env_index, None)
        self.ptr.pop(env_index, None)

    def act(self, observations: list[dict]) -> np.ndarray:
        pending = [i for i in range(len(observations))
                   if i not in self.chunk
                   or self.ptr.get(i, 0) >= min(self.reuse, len(self.chunk[i]))]
        if pending:
            chunks = self._forward([observations[i] for i in pending])
            for i, ch in zip(pending, chunks):
                self.chunk[i] = ch
                self.ptr[i] = 0

        rows = []
        for i in range(len(observations)):
            p = self.ptr.get(i, 0)
            row = self.chunk[i][min(p, len(self.chunk[i]) - 1)]
            self.ptr[i] = p + 1
            rows.append(sanitize(wheels_to_base(row)))
        return np.stack(rows, axis=0)

    def timing(self) -> dict:
        if not self.forward_s:
            return {}
        a = np.array(self.forward_s)
        return {"forwards": int(self.calls), "median_ms": round(float(np.median(a)) * 1000, 1),
                "p90_ms": round(float(np.percentile(a, 90)) * 1000, 1)}


def main() -> int:
    ckpt = os.environ.get("ECM27_ACT_CKPT", DEFAULT_CKPT)
    reuse = int(os.environ.get("ECM27_ACT_REUSE", str(DEFAULT_REUSE)))
    threads = int(os.environ.get("ECM27_ACT_THREADS", "0"))
    endpoint = os.environ["ECM27_EVAL_ENDPOINT"]
    timeout = 300 * 60

    runtime = ACTRuntime(ckpt, reuse, threads)
    print(f"[act-policy] endpoint={endpoint} ckpt={ckpt} reuse={reuse}"
          f" chunk={runtime.cfg.chunk_size} action_dim={runtime.action_dim}"
          f" cameras={[k.split('.')[-1] for k in runtime.img_keys]}", flush=True)

    channel = grpc.insecure_channel(
        endpoint, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)])
    grpc.channel_ready_future(channel).result(timeout=timeout)
    client = PolicyClient(channel)

    transition = client.get_observation(pb.Empty(), timeout=timeout)
    n_env = len(transition.terminated)
    print(f"[act-policy] n_envs={n_env}", flush=True)
    for i in range(n_env):
        runtime.reset(i)

    step = 0
    while True:
        for i, (term, trunc) in enumerate(zip(transition.terminated, transition.truncated)):
            if term or trunc:
                runtime.reset(i)
        actions = runtime.act([decode(o) for o in transition.observations])
        request = pb.ActionBatch(actions=[pb.Action(values=row) for row in actions])
        try:
            transition = client.step(request, timeout=timeout)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                print(f"[act-policy] rpc end: {error.code()} {error.details()}", flush=True)
                break
            transition = client.get_observation(pb.Empty(), timeout=timeout)
        step += 1
        alive = sum(1 for t, r in zip(transition.terminated, transition.truncated) if not (t or r))
        if alive == 0:
            print(f"[act-policy] all episodes finished at step={step}", flush=True)
            break
        if step % 500 == 0:
            print(f"[act-policy] step={step} alive={alive} timing={runtime.timing()}", flush=True)
    print(f"[act-policy] done steps={step} timing={runtime.timing()}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
