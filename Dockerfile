# 探路提交镜像：零训练、纯 numpy、离线可跑
# 构建：docker buildx build --platform linux/amd64 -t ghcr.io/<owner>/ecm327-policy:latest .
# 构建上下文为本仓库根目录（Dockerfile 与 robofinals/、policy/ 同级）。
FROM python:3.12-slim

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    ECM27_MEAN_TRAJ=/app/mean_traj.npz
# 回放步数不写死：镜像启动时按 npz 里的 duration_s ÷ 0.02 s 控制步算出来
# （ECM27_TOTAL_STEPS 只作为临时覆盖手段，不设即按官方控制步对齐）。

WORKDIR /app

# 版本与官方 examples/policy_docker/Dockerfile 保持一致，避免评测机侧 protobuf 不兼容
RUN python -m pip install --no-cache-dir \
    grpcio==1.85.3 protobuf==7.36.2 numpy==2.3.1

COPY robofinals /app/robofinals
COPY policy/mean_policy.py /app/mean_policy.py
COPY policy/mean_traj.npz /app/mean_traj.npz

RUN python -c "import numpy as np, sys; d=np.load('/app/mean_traj.npz'); print('traj', d['traj'].shape, d['traj'].dtype); sys.exit(0 if d['traj'].shape[1]==19 else 1)"

ENTRYPOINT ["python", "-u", "/app/mean_policy.py"]
