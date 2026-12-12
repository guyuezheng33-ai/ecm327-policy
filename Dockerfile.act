# 有训练的提交镜像：官方 ACT 基线检查点（checkpoint-40000）+ CPU 推理
# 构建（本机无 docker，实际由 .github/workflows/build-act-image.yml 在 amd64 runner 上构建）：
#   docker buildx build --platform linux/amd64 -f Dockerfile.act -t ghcr.io/<owner>/ecm327-policy-act:latest .
#
# 与 Dockerfile（回放版）的关系：回放版原样保留，这个是并行的第二个可交付件。
# 权重不进 git：构建前把 checkpoint-40000/pretrained_model 放到 ./act_ckpt（CI 里由 workflow 下载）。
FROM python:3.12-slim

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    ECM27_ACT_CKPT=/app/act_ckpt \
    ECM27_ACT_REUSE=auto \
    OMP_NUM_THREADS=4 \
    MPLBACKEND=Agg

WORKDIR /app

# torch 走 CPU 轮子（cu 版镜像会多几个 GB 且评测机不一定有卡）；lerobot 只用它的 ACT 实现。
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.11.0 torchvision==0.26.0 \
 && python -m pip install --no-cache-dir \
        "lerobot==0.6.1" \
        "grpcio==1.85.3" "protobuf==7.36.2" "numpy==2.2.6" \
        "opencv-python-headless==4.13.0.92" "safetensors==0.8.0"

COPY robofinals /app/robofinals
COPY policy /app/policy
COPY act_ckpt /app/act_ckpt

# 启动前自检：权重、归一化统计量、动作维度、19 维输出都要对；错一个就别开跑。
RUN python - <<'PY'
import os, sys
import numpy as np
sys.path.insert(0, "/app")
from policy.act_policy import ACTRuntime, wheels_to_base, sanitize
rt = ACTRuntime(os.environ["ECM27_ACT_CKPT"], reuse=os.environ.get("ECM27_ACT_REUSE", "auto"))
assert rt.action_dim == 20, rt.action_dim
assert rt.cfg.chunk_size >= rt.reuse, (rt.cfg.chunk_size, rt.reuse)
row = sanitize(wheels_to_base(np.arange(20, dtype=np.float32)))
assert row.shape == (19,), row.shape
assert np.all(np.isfinite(row))
print("act ckpt ok:", rt.cfg.chunk_size, rt.action_dim, "reuse", rt.reuse)
PY

ENTRYPOINT ["python", "-u", "/app/policy/act_policy.py"]
