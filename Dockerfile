# 探路提交镜像：零训练、纯 numpy、离线可跑
# 构建：docker buildx build --platform linux/amd64 -t ghcr.io/<owner>/ecm327-policy:latest .
# 构建上下文为本仓库根目录（Dockerfile 与 robofinals/、policy/ 同级）。
FROM python:3.12-slim

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    ECM27_MEAN_TRAJ=/app/policy/mean_traj.npz
# 回放步数不写死：镜像启动时按 npz 里的 duration_s ÷ 0.02 s 控制步算出来
# （ECM27_TOTAL_STEPS 只作为临时覆盖手段，不设即按官方控制步对齐）。
# 位姿纠偏默认关闭（ECM27_TRACK 不设即 0），理由见 policy/tracking.py：
# 数据集里 obs 的 eef 位姿与 19 维动作位姿不同框，纠偏会推错方向。

WORKDIR /app

# 版本与官方 examples/policy_docker/Dockerfile 保持一致，避免评测机侧 protobuf 不兼容
RUN python -m pip install --no-cache-dir \
    grpcio==1.85.3 protobuf==7.36.2 numpy==2.3.1

COPY robofinals /app/robofinals
COPY policy /app/policy

RUN python -c "import numpy as np, sys; d=np.load('/app/policy/mean_traj.npz'); print('traj', d['traj'].shape, d['traj'].dtype); sys.exit(0 if d['traj'].shape[1]==19 else 1)" \
 && python -c "import sys, policy.tracking as t; print('tracking gains', t.GAIN_POS, t.GAIN_ROT); sys.exit(0 if (t.GAIN_POS, t.GAIN_ROT)==(0.0, 0.0) else 1)" \
 && python -c "import policy.mean_policy as m; print('policy ok', m.MeanTrajectoryPolicy)"

ENTRYPOINT ["python", "-u", "/app/policy/mean_policy.py"]
