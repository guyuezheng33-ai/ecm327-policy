# 有训练版提交件：官方 ACT 检查点 + CPU 推理

第二份可交付件，与回放版（`policy/mean_policy.py`）并行存在。回放版是"零训练、必然拿不到分、
只为走通接口"的探路件；这一份是"看观测、能自己纠错"的真实策略，用组织方自己发布的基线权重。

**它不是我们的模型。** 权重是官方 `sgeaichallenge/ecm27_sim_track` 仓里的
`checkpoint-40000/pretrained_model`（207,047,952 B，sha256 `065552ca…bd35af2`）。我们做的是把它
装进符合接口契约的服务端，并证明它在本机 CPU 上跑得动、跑得对。

## 1. 为什么要换成它

回放版的死因是量出来的，不是猜的（`docs/../CLOSED_LOOP_FEASIBILITY.md` 同源实验）：

- 227 条演示的初始底座位姿**标准差全为 0**（0.4000, −0.8500, 90.00°），全部采在官方锚点上；
  评测每局却是 ±0.10 m / ±10° 随机。
- 底座随机后，回放动作与真实可达位置的中位偏差 1.07 m（p90 1.34 m）；首帧刚体对齐只能把
  位置 RMSE 压 1–13%，抓取点仍差 16.35 cm，<2 cm 配对 **0%**。
- 估算每局命中率 ≈0.25%，20 局至少命中一次 ≈4.9%。纯回放期望 0 分。

ACT 读三路图像，底座偏了它理论上能看着改——这是回放做不到的。

## 2. 四个必须做对的工程点

| 点 | 不做的后果 | 依据 |
| --- | --- | --- |
| **自己做反归一化** | 左臂 x 预测成 −0.887 m（真值 +0.355） | `predict_action_chunk` 返回归一化空间；统计量在检查点的 `policy_preprocessor_step_3_normalizer_processor.safetensors` 里，全 MEAN_STD |
| **动作分块复用 h=10** | 45000 步 × 0.30 s ≈ 225 min，贴着 300 min 上限 | 同检查点复现：h=0/5/10 的左臂位置误差 0.0075/0.0078/0.0079 m，**前 10 步几乎无损失** |
| **20 → 19 维** | 维度不合法，评测端 `INVALID_ARGUMENT` | 检查点输出 20 维 legacy，末 4 维为四轮轮速；按 README：`vx=(w1+w2+w3+w4)/4`、`vy=(−w1+w2−w3+w4)/4`、`wz=(−w1+w2+w3−w4)/4` |
| **夹爪直通不改符号** | 抓取全程反向 | 数据集里夹爪是 ±1、负=闭合，与官方 19 维约定一致 |

## 3. 本机实测（checkpoint-40000，CPU，Python 3.13，torch 2.11.0+cpu）

真实演示帧（480×640 → 224×224，三路图像 + 77 维关节），冷启动单步：

| 指标 | 值 |
| --- | --- |
| 单次前向（batch 1，含图像 resize） | 中位 **298 ms**（p90 445） |
| 单次前向（batch 2） | 中位 321 ms |
| 分块复用下每集 45000 步折算 | **22.3 min**（reuse=10）→ 远低于 300 min |
| 非有限值 | 0 |
| 右夹爪翻转（24 个采样点） | 10 次（回放版同期为 8 次/6192 步） |

与真值动作的通道组 MAE（同一检查点，运行时复现 `docs/ACT_CPU_PROBE.md` 的离线数字）：

| 通道组 | ACT MAE | 真值 std | 归一化 | 回放版 MAE |
| --- | --- | --- | --- | --- |
| 左臂位置 | 0.0114 m | 0.4554 | 0.025 | 0.087 |
| 左臂姿态 | 0.0125 | 0.3424 | 0.037 | 0.177 |
| 右臂位置 | 0.0363 m | 0.6209 | 0.058 | 0.096 |
| 右臂姿态 | 0.0458 | 0.4948 | 0.093 | 0.240 |
| 夹爪 | 0.0313 | 0.9428 | 0.033 | 0.270 |

## 4. 怎么跑（本地，无需仿真）

```powershell
# 1) 接口契约冒烟：假评测服务端（同 proto、同张量形状），跑真正的入口
$env:ECM27_ACT_CKPT = 'F:\sea_data\ecm27_eval\ckpt\checkpoint-40000\pretrained_model'
python policy\smoke_local.py --envs 1 --steps 50 --entry policy\act_policy.py
# 期望：[smoke] PASS，dims=[19]，nan=0，forwards 约为 steps/10

# 2) 真实帧自检：时延、夹爪翻转、逐通道 MAE
python policy\act_selfcheck.py --manifest <probe>/manifest.json --ckpt $env:ECM27_ACT_CKPT --samples 24
```

## 5. 镜像

`Dockerfile.act` + `.github/workflows/build-act-image.yml`：CI 从官方 HF 仓拉 checkpoint-40000
（权重不进 git），装 CPU 轮子（`torch==2.11.0` + `torchvision==0.26.0`）、`lerobot==0.6.1`、
`opencv-python-headless`，构建时跑一次自检（动作维度 20、chunk ≥ reuse、19 维输出、无 NaN），
推到 `ghcr.io/<owner>/ecm327-policy-act`，然后把刚推的镜像拉回来、连假评测服务端跑 30 步（`policy/mock_server.py`）：容器起不来、连不上、动作不合法都会让构建失败。当前公开 digest：`sha256:0101487e…606844194`。

## 6. 边界（先写死，避免事后找补）

- 检查点在底座完全静止的演示上训练；评测有 ±10 cm / ±10° 抖动，**这是分布外**。能不能扛住，
  只有官方评测能回答。本文件不提供任何分数估计。
- 未做任何微调：没有 GPU、没有仿真，任何"我改进了权重"的说法都不可验证，因此不做。
- 底盘中位指令为 0，但非零残差存在（max|.| 0.31、mean|.| 0.039 m/s 量级）。保持原样，不裁剪，
  以免把检查点的行为改成另一种未经验证的行为。
- 与回放版一样，本件不含任何 `delta_*` 数字；Data Rx 台账的 `calibration` 三统计量仍为 `null`。

