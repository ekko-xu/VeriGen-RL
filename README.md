# VeriGen-RL

**面向后训练实习的工程项目。** 给定一道数学或 Python 题和一份候选解，模型先写批评，再回答能否通过，并给出通过概率。项目把三个问题分开检验。判断对不对？报出的 80% 有多可信？把这条批评交给解题模型后，能多改对几题？

**已验证**　Mac CPU 离线完成合成数据构建、真实 tiny-Qwen3 前反向与权重更新、冻结参考切换、五臂重载、留出候选选解、三项干预及图表复现。v3 已完成单卡 4090 的 4B 预检与四个训练臂导出，基线和训练臂已通过文件校验。新版留出池已按公开函数名重采 MBPP+，详见[冻结权重评测流程](docs/4090_RUNBOOK.md#已有完整-v3-权重时只做评测)。**待验证**　批量推理吞吐、正式五臂成绩与干预结果。当前没有可用于简历的真实准确率或提升数字。

## 五分钟上手

需要 Python 3.12、uv 和 Git。Apple Silicon 在仓库根目录运行下列命令。首次安装需要下载依赖，具体时间取决于网络。冒烟过程不下载模型，不调用 API。

```sh
uv sync --locked --extra dev
uv run python scripts/run_smoke_e2e.py --out artifacts/cpu
uv run python scripts/run_smoke_e2e.py --out artifacts/cpu
uv run pytest -q
uv run ruff check
uv lock --check
```

第一遍打开 `artifacts/cpu/build-report/report.md`，同目录有 4 张 SVG、4 张 PNG 和包含所有区间的 `statistics.json`。第二遍应看到 10 次 `Verified, skipping`。改过代码或配置请使用新目录。Linux x86_64 CPU 需要 `libseccomp.so.2`，在 sync 和每次 run 时加 `--extra cpu`。macOS 判题使用系统 libsandbox。沙箱不可用时直接失败。

这 24 题由 16 题训练、4 题验证、4 题留出组成。候选及教师样例为合成输入，训练和判断使用真实的两层随机初始化 Qwen，CPU 评测限制 XML 语法。每个学习臂两步只检查实现是否连通。所有图表标注 **[SMOKE ONLY - NOT REAL BENCHMARK]**。

## 数据如何流动

```mermaid
flowchart LR
    A[题族切分] --> B[SHA-256 和 5-gram 泄漏门禁]
    B --> C[训练 / 验证池]
    C --> D[并发采样与 SQLite 账本]
    D --> E[数学判等 / Python 两层测试]
    E --> F[训练候选批评拒绝采样]
    F --> G[1 · Scalar-ORM]
    F --> H[2 · SFT-GenRM]
    H --> I[3 · RLVR-Bin]
    H --> J[4 · RLVR-Calib]
    B --> K[隔离保留题 / 未见生成器]
    K --> L[冻结后五臂评分]
    M[0 · Base-Judge] --> L
    G --> L
    H --> L
    I --> L
    J --> L
    L --> N[选解 / 三项干预 / 按题配对区间]
```

| 臂 | 训练信号 | 重点检查 |
| --- | --- | --- |
| 0 Base-Judge | 冻结底座零样本 | 起点与格式合规率 |
| 1 Scalar-ORM | 同一批候选，最后有效 token 线性头、BCE、验证集温度缩放 | 标量评分能否选对 |
| 2 SFT-GenRM | 只监督通过拒绝采样的批评和判决片段 | 学会解释后的表现 |
| 3 RLVR-Bin | 从 Arm 2 初始化，二元正确性与格式奖励 | 在线强化学习的增量 |
| 4 RLVR-Calib | 从 Arm 2 初始化，方向与 Brier 得分，按生成器均衡采样 | 过度自信和困难错解误放 |

Arm 4 同时改变奖励和采样。仅比较 Arm 3 与 4 不能把差异全归给 Brier。训练侧自然困难错解优先，目标 PASS / HARD_FAIL / EASY_FAIL 为 50% / 35% / 15%。验证与测试分开，主评测保留自然频率。代码过基础测试但没过增强测试才算 HARD_FAIL。超时没有二元真值。

## 为什么概率值得训练

令 $p=P(\mathrm{PASS}\mid x,s)$，$y\in\{0,1\}$ 是独立判题器的标签。只有 $p\ge 0.5$ 时才能输出 PASS。方向冲突与 XML 非法直接扣分。合法输出的主奖励为

$$R=w_a\mathbf 1[(p\ge 0.5)=y]+w_b[1-(p-y)^2],\qquad w_a\ge 0,\ w_b>0.$$

若真实后验为 $q$，则 $\mathbb E[(p-y)^2]=(p-q)^2+q(1-q)$。报 $p=q$ 既选中期望正确率最高的方向，又唯一最小化平方误差。因此在指定后验和合法输出上，诚实报概率是唯一最优策略。额外扣除 $w_{fp}\mathbf 1[p\ge 0.5,y=0]p^2$ 会改变最优解，只能作为消融。采样改变训练分布后，仍要在目标分布重新测校准。

[在线训练](src/verigen_rl/training/train_rlvr.py) 默认用组内中心化 $A_i=r_i-\bar r$，固定长度分母与非对称裁剪 $[0.8,1.28]$。奖励全相等的组在重试后跳过优化器和调度器。单底座挂训练与冻结 SFT 两套 LoRA。[分块算子](src/verigen_rl/training/memory_ops.py) 与回放限制词表投影位置并分块做归一化。参考惩罚使用 $d=\log\pi_{ref}-\log\pi_\theta$ 和 $\exp(d)-1-d$。这是采样估计，单步值有噪声。

## 如何读结果

- 每题固定 16 个候选，按同一顺序取 1、2、4、8、16 个前缀。Pass@1 是均匀抽一个的期望。数学比较多数、最高分与同答案概率加总，代码比较最高分与前二中至少一条通过。
- 预先固定首个候选做一次改写、对抗语气和反向批评前缀干预。净收益为救回数减改坏数，再除以可重评的修订数，另报覆盖。干预只能测模型对文本变化的敏感性。
- 同题整组配对，按域和题型重采样 20,000 次。精确 McNemar 检验只解释预先固定的二元终点。非法判决计错，配对概率指标只用双方都有合法概率的交集。
- ProcessBench 只做冻结后的整条推理链二分类。官方 EvalPlus 测试需要单独审核来源与适配，内置断言没有官方成绩资格。

### 正式结果待填

以下仅为栏位。真实实验须通过完整清单、泄漏、权重和评测证据校验，合成结果不能填入。

| 臂 | Accuracy | Brier ↓ | ECE ↓ | Hard FPR ↓ | BoN@16 | 改写净收益 |
| --- | --- | --- | --- | --- | --- | --- |
| Base-Judge | — | — | — | — | — | — |
| Scalar-ORM | — | — | — | — | — | 不适用 |
| SFT-GenRM | — | — | — | — | — | — |
| RLVR-Bin | — | — | — | — | — | — |
| RLVR-Calib | — | — | — | — | — | — |

## 4090 复现入口

[实跑操作手册](docs/4090_RUNBOOK.md) 包含完整私有文件格式、CPU 准备、显存探测、监控与恢复。以下命令适用于**已获授权的独占 Linux 单卡**。共享 SHARED 只走手册里的午夜控制器。先在私有目录准备七份快照、模型、提供者配置以及分别保管的测试输入。开发集调用使用授权后端，可能计费。

[方案 A 模板](configs/4090/providers.scheme_a.example.yaml) 可用 `uv run python scripts/run_4090_pipeline.py --check-providers --providers configs/4090/providers.scheme_a.example.yaml` 离线检查。OpenAI 主机禁用于开发与蒸馏。隔离采样默认仅回环，使用远端服务需显式加 `--allow-remote-ood`。具体授权、预算及跨机复制流程见[操作手册](docs/4090_RUNBOOK.md#方案-a-的离线检查和执行顺序)。

在仓库外的 `providers.yaml` 可设 `dev_limits: {MBPP: 374, MATH: 800, GSM8K: 300}` 和 `distill_limit: 2000`。省略时使用全量。先审全库，再按数据集、切分和题族选题，教师只看按判定和生成器分层的训练候选。预算变化须换运行目录。若实际选中 1,337 题，两路各 5 次共 13,370 次，再加至多 2,000 次教师请求。独立 OOD 池另需 16,672 条。费用假设和例外见手册。

`scripts/export_holdout_keys.py` 使用固定的官方来源，在独立私有目录中核对数学答案、执行两层代码断言并导出 ProcessBench。只导出判题键，仍需单独准备未见生成器候选池并封存。

```bash
set -euo pipefail
umask 077
export W="$HOME/private-run" R="$HOME/private-run/run" M="$HOME/private-run/model" H="$HOME/private-run/holdout"
uv sync --locked --extra cpu
prep=(.venv/bin/python scripts/run_4090_pipeline.py --run-dir "$R" --cache-dir "$W/sources" --providers "$W/providers.yaml")
"${prep[@]}" prepare-data
.venv/bin/python scripts/export_holdout_keys.py --run-dir "$R" --sources-dir "$W/sources" --holdout "$H"
"${prep[@]}" sample-pool
"${prep[@]}" distill-sft
.venv/bin/python scripts/prepare_holdout.py --run-dir "$R" --holdout "$H"
export CUDA_VISIBLE_DEVICES=0
uv sync --locked --extra gpu
P=$(mktemp -d "$W/probe.XXXXXXXX")
.venv/bin/python scripts/preflight_4090.py --model-path "$M" --out "$P"
job=(.venv/bin/python scripts/run_4090_pipeline.py --run-dir "$R" --model-path "$M" --preflight "$P" --holdout "$H")
for arm in orm sft rlvr_bin rlvr_calib; do "${job[@]}" train-arm --arm "$arm"; done
"${job[@]}" eval-all
"${job[@]}" build-report
```

配置目标为 Qwen3-4B-Instruct-2507、BF16、LoRA 32/64、总长 2,048、每组 8 条。真实峰值门槛严格小于 20,000,000,000 字节，静态检查不能放行。

## 代码阅读路线

[项目协议与公式](docs/ARCHITECTURE.md) · [数据与沙箱](docs/PHASE2.md) · [训练与显存](docs/PHASE3.md) · [15 个设计问题](docs/DESIGN.md) · [运行手册](docs/4090_RUNBOOK.md)
