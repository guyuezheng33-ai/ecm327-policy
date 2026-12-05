"""本地冒烟：起一个假评测服务端（同 proto、同张量形状），跑真正的提交入口。

目的：在没有 Isaac Sim、没有 CUDA 的本机上，先证明「镜像里那段循环」不会崩、不会发出
越界动作、能正确处理 terminated/reset。跑通再谈构建镜像。

用法：
    python smoke_local.py                 # 默认 9 个环境、60 步
    python smoke_local.py --envs 27 --steps 200
"""

from __future__ import annotations

import argparse
import math
import os
import socket
import subprocess
import sys
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from robofinals.distributed import policy_v1_pb2 as pb

FP = 480 * 640 * 3
HD = 224 * 224 * 3


def _obs() -> pb.Observation:
    return pb.Observation(
        first_person_camera_rgb=np.zeros(FP, dtype=np.uint8).tobytes(),
        left_hand_camera_rgb=np.zeros(HD, dtype=np.uint8).tobytes(),
        right_hand_camera_rgb=np.zeros(HD, dtype=np.uint8).tobytes(),
        actions=np.zeros(19, dtype="<f4").tobytes(),
        joint_pos=np.zeros(77, dtype="<f4").tobytes(),
        joint_vel=np.zeros(77, dtype="<f4").tobytes(),
        eef_pos=np.zeros(6, dtype="<f4").tobytes(),
        eef_quat=np.array([0, 0, 0, 1, 0, 0, 0, 1], dtype="<f4").tobytes(),
        gripper_pos=np.zeros(2, dtype="<f4").tobytes(),
    )


def make_handler(n_envs: int, n_steps: int, log: dict):
    state = {"step": 0}

    def get_observation(request, context):
        return pb.Transition(observations=[_obs() for _ in range(n_envs)],
                             terminated=[False] * n_envs,
                             truncated=[False] * n_envs)

    def step(request, context):
        state["step"] += 1
        rows = [list(a.values) for a in request.actions]
        log["n_actions"] = len(rows)
        log["dims"] = sorted({len(r) for r in rows})
        log["max_abs_arm"] = max((max(abs(v) for v in r[0:3] + r[7:10]) for r in rows), default=0.0)
        log["max_abs_base"] = max((max(abs(v) for v in r[16:19]) for r in rows), default=0.0)
        log["nan"] = sum(1 for r in rows for v in r if not math.isfinite(v))
        log["steps"] = state["step"]
        done = state["step"] >= n_steps
        transition = pb.Transition(observations=[_obs() for _ in range(n_envs)],
                                   terminated=[done] * n_envs,
                                   truncated=[False] * n_envs)
        if done:
            transition.final_observations.extend([_obs() for _ in range(n_envs)])
        return transition

    handlers = {
        "GetObservation": grpc.unary_unary_rpc_method_handler(
            get_observation, request_deserializer=pb.Empty.FromString,
            response_serializer=pb.Transition.SerializeToString),
        "Step": grpc.unary_unary_rpc_method_handler(
            step, request_deserializer=pb.ActionBatch.FromString,
            response_serializer=pb.Transition.SerializeToString),
    }
    return grpc.method_handlers_generic_handler("ecm27.policy.v1.Policy", handlers)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=9)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--entry", default=str(HERE / "mean_policy.py"))
    ap.add_argument("--tempo", choices=("auto", "on", "off"), default="auto",
                    help="auto: 只有 mean_policy 检查 total_steps/playback_s（回放节奏），"
                         "act_policy 不检查（它没有时间轴）")
    args = ap.parse_args()
    entry_name = Path(args.entry).stem
    check_tempo = args.tempo == "on" or (args.tempo == "auto" and entry_name.startswith("mean"))

    port = free_port()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4),
                         options=[("grpc.max_send_message_length", 64 * 1024 * 1024),
                                  ("grpc.max_receive_message_length", 64 * 1024 * 1024)])
    log: dict = {}
    server.add_generic_rpc_handlers([make_handler(args.envs, args.steps, log)])
    server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()

    env = dict(os.environ)
    env["ECM27_EVAL_ENDPOINT"] = f"127.0.0.1:{port}"
    env["ECM27_MEAN_TRAJ"] = str(HERE / "mean_traj.npz")
    env.pop("ECM27_TOTAL_STEPS", None)   # 走默认节奏：按 npz duration_s ÷ 0.02 s 算步数
    env["PYTHONPATH"] = str(HERE.parent)

    with np.load(HERE / "mean_traj.npz") as npz:
        dur = float(npz["duration_s"][0]) if "duration_s" in npz else float(len(npz["traj"])) / 30.0
    expect_steps = round(dur / 0.02)

    proc = subprocess.Popen([sys.executable, "-u", args.entry], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        out, _ = proc.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        print("[smoke] TIMEOUT\n", out[-3000:])
        server.stop(0)
        return 1
    server.stop(0)
    print("[smoke] entry output tail:\n" + "\n".join(out.strip().splitlines()[-5:]))
    print("[smoke] observed:", log)
    ok = (log.get("n_actions") == args.envs and log.get("dims") == [19]
          and log.get("max_abs_arm", 99) <= 10.0 and log.get("max_abs_base", 99) <= 10.0
          and log.get("nan") == 0)
    tempo_ok = (not check_tempo) or (f"total_steps={expect_steps}" in out and "playback_s=" in out)
    if not tempo_ok:
        print(f"[smoke] tempo MISMATCH: expect total_steps={expect_steps} (duration {dur:.2f}s)")
    print("[smoke]", "PASS" if (ok and tempo_ok) else "FAIL")
    return 0 if (ok and tempo_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
