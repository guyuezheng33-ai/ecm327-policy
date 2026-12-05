"""零训练提交策略：整条回放一条真实演示（离均值最近的那条，medoid）。

用途不是拿分，而是拿官方逐里程碑反馈：镜像能在评测机上跑通、拿到逐里程碑得分，
我们才有第一条外部标签。

为什么是"一条真实演示"而不是"373 条的平均"：夹爪是 0/1 指令，各演示的抓取时刻不同，
均值把开合抹平成几乎不动的手（实测每步幅值 0.0030、夹爪只翻转 2 次），而 medoid 是
真的有人做成过的一条完整动作（每步幅值 0.0145、夹爪翻转 8 次）。这是结构判断，
不是分数判断——本机没有仿真器，分数只能等官方评测。

设计要点：
- 回放速度对齐官方控制步：服务端 control step = 0.02 s 仿真时间（README 接口契约），
  所以总步数 = 演示时长 / 0.02。演示时长取 npz 里 build_mean_traj 写入的 duration_s
  （所选演示的真实时长），不再手拍一个 10500 步 —— 那是 210 s。
- 每个环境独立计数，按 tempo 把 900 步轨迹铺到 total_steps 个控制步。
- 轨迹走完就保持末帧位姿（不发越界值，避免 INVALID_ARGUMENT 直接丢分）。
- terminated/truncated 时重置该环境计数。
- 全程无 GPU、无网络、无模型权重，只有 numpy + 一份 npz。
"""

from __future__ import annotations

import os
import sys

import grpc
import numpy as np

from policy.tracking import ENABLED_GAINS, correct_row
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient

CONTROL_DT_S = 0.02   # 官方控制步（仿真时间）
DATA_FPS = 30.0       # ECM 2027 训练数据帧率
TRACK_ENV = "ECM27_TRACK"   # "1" 才启用位姿纠偏；默认关闭（理由见 policy/tracking.py）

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
ARM_LIMIT = 10.0
BASE_LIMIT = 10.0


def decode(observation):
    return {name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy()
            for name, (dtype, shape) in FIELD_SHAPES.items()}


class MeanTrajectoryPolicy:
    def __init__(self, npz_path: str, total_steps: int | None = None, track: bool = False):
        data = np.load(npz_path)
        self.traj = np.asarray(data["traj"], dtype=np.float32)
        self.n = len(self.traj)
        duration = float(np.ravel(data["duration_s"])[0]) if "duration_s" in data else 0.0
        if duration <= 0:
            duration = self.n / DATA_FPS
        self.duration_s = duration
        if total_steps:
            self.total_steps = int(total_steps)
        else:
            self.total_steps = max(round(duration / CONTROL_DT_S), 1)
        self.step = {}
        self.track = bool(track)
        self.track_info: dict = {}

    @property
    def playback_s(self) -> float:
        return self.total_steps * CONTROL_DT_S

    def reset(self, env_index: int) -> None:
        self.step[env_index] = 0

    def _row(self, k: int) -> np.ndarray:
        idx = min(int(k * self.n / self.total_steps), self.n - 1)
        row = self.traj[idx].astype(np.float32).copy()
        row[0:3] = np.clip(row[0:3], -ARM_LIMIT, ARM_LIMIT)
        row[7:10] = np.clip(row[7:10], -ARM_LIMIT, ARM_LIMIT)
        row[16:19] = np.clip(row[16:19], -BASE_LIMIT, BASE_LIMIT)
        for a, b in ((3, 7), (10, 14)):
            q = row[a:b].astype(np.float64)
            nq = float(np.linalg.norm(q))
            row[a:b] = (q / nq if nq > 1e-6 else np.array([0, 0, 0, 1.0])).astype(np.float32)
        return row

    def act(self, observations):
        rows = []
        for i in range(len(observations)):
            k = self.step.get(i, 0)
            row = self._row(k)
            if self.track:
                row, self.track_info = correct_row(row, observations[i], **ENABLED_GAINS)
            rows.append(row)
            self.step[i] = k + 1
        return np.stack(rows, axis=0)


def main() -> int:
    npz_path = os.environ.get("ECM27_MEAN_TRAJ", "/app/mean_traj.npz")
    raw_steps = os.environ.get("ECM27_TOTAL_STEPS", "").strip()
    total_steps = int(raw_steps) if raw_steps else None
    endpoint = os.environ["ECM27_EVAL_ENDPOINT"]
    timeout = 300 * 60
    track = os.environ.get(TRACK_ENV, "0").strip() == "1"
    policy_probe = MeanTrajectoryPolicy(npz_path, total_steps, track=track)
    print(f"[mean-policy] endpoint={endpoint} traj={npz_path} frames={policy_probe.n}"
          f" duration_s={policy_probe.duration_s:.2f} total_steps={policy_probe.total_steps}"
          f" playback_s={policy_probe.playback_s:.2f} (control_dt={CONTROL_DT_S})"
          f" track={track}", flush=True)

    channel = grpc.insecure_channel(
        endpoint, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)])
    grpc.channel_ready_future(channel).result(timeout=timeout)
    client = PolicyClient(channel)
    policy = policy_probe

    transition = client.get_observation(pb.Empty(), timeout=timeout)
    n_ep = len(transition.terminated)
    print(f"[mean-policy] n_envs={n_ep}", flush=True)
    for i in range(n_ep):
        policy.reset(i)

    step = 0
    while True:
        for i, (term, trunc) in enumerate(zip(transition.terminated, transition.truncated)):
            if term or trunc:
                policy.reset(i)
        actions = policy.act([decode(o) for o in transition.observations])
        request = pb.ActionBatch(actions=[pb.Action(values=row) for row in actions])
        try:
            transition = client.step(request, timeout=timeout)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                print(f"[mean-policy] rpc end: {error.code()} {error.details()}", flush=True)
                break
            transition = client.get_observation(pb.Empty(), timeout=timeout)
        step += 1
        alive = sum(1 for t, r in zip(transition.terminated, transition.truncated) if not (t or r))
        if alive == 0:
            print(f"[mean-policy] all episodes finished at step={step}", flush=True)
            break
        if step % 500 == 0:
            print(f"[mean-policy] step={step} alive={alive}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
