"""容器冒烟用的假评测服务端：监听 TCP，等一个策略客户端连进来，跑 N 步后写报告退出。

与 `smoke_local.py` 的分工：
- `smoke_local.py` 在**同一台机器同一进程树**里起服务端 + 子进程跑入口，本机验证用；
- 本文件只起服务端、把端口交给外面（`docker run --network host`），用来证明**镜像本身**能连上、
  能发合法动作——这是代码级冒烟证明不了的那一层。

退出码 0 仅当：动作维度全为 19、无 NaN/Inf、臂与底盘都在 ±10 以内、收到的动作条数等于环境数。
报告写到 `--report` 指向的 JSON，CI 直接读。

用法：
    python policy/mock_server.py --envs 1 --steps 30 --port 50551 --report /tmp/mock.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
from concurrent import futures
from pathlib import Path

import grpc
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))

from robofinals.distributed import policy_v1_pb2 as pb  # noqa: E402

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


def build_handler(n_envs: int, n_steps: int, log: dict):
    state = {"step": 0}

    def get_observation(request, context):
        return pb.Transition(observations=[_obs() for _ in range(n_envs)],
                             terminated=[False] * n_envs, truncated=[False] * n_envs)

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
                                   terminated=[done] * n_envs, truncated=[False] * n_envs)
        if done:
            transition.final_observations.extend([_obs() for _ in range(n_envs)])
        return transition

    return grpc.method_handlers_generic_handler("ecm27.policy.v1.Policy", {
        "GetObservation": grpc.unary_unary_rpc_method_handler(
            get_observation, request_deserializer=pb.Empty.FromString,
            response_serializer=pb.Transition.SerializeToString),
        "Step": grpc.unary_unary_rpc_method_handler(
            step, request_deserializer=pb.ActionBatch.FromString,
            response_serializer=pb.Transition.SerializeToString),
    })


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    log: dict = {}
    done = threading.Event()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4),
                         options=[("grpc.max_send_message_length", 64 * 1024 * 1024),
                                  ("grpc.max_receive_message_length", 64 * 1024 * 1024)])
    server.add_generic_rpc_handlers([build_handler(args.envs, args.steps, log)])
    server.add_insecure_port(f"0.0.0.0:{args.port}")
    server.start()
    print(f"[mock] listening on 0.0.0.0:{args.port} envs={args.envs} steps={args.steps}", flush=True)

    def watch():
        while log.get("steps", 0) < args.steps:
            time.sleep(0.2)
        done.set()

    threading.Thread(target=watch, daemon=True).start()
    done.wait(args.timeout)
    server.stop(0)

    ok = (log.get("steps", 0) >= args.steps
          and log.get("n_actions") == args.envs
          and log.get("dims") == [19]
          and log.get("nan") == 0
          and log.get("max_abs_arm", 99) <= 10.0
          and log.get("max_abs_base", 99) <= 10.0)
    log["ok"] = bool(ok)
    Path(args.report).write_text(json.dumps(log, indent=1), encoding="utf-8")
    print(f"[mock] report {args.report} ok={ok} {log}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

