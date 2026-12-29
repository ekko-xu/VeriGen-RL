# VeriGen-RL

**一个能看出答案有错的模型，能否帮另一个模型改对？** VeriGen-RL 用数学和 Python 题检验三种能力。给定题目和候选解，先看验证器能否判断正误，再看它能否从 16 个答案中挑对一个，最后把批评交给解题模型修改一次。

同一张 24 GB RTX 4090、同一底座 Qwen3-4B-Instruct-2507，比较五种验证器。训练使用 PyTorch、Transformers 和 PEFT，评测时各组使用同一批候选。

| 问题 | 主要发现 |
| --- | --- |
| 判断得更准吗？ | 16,625 条可判候选中，校准方案相对二元奖励基线从 **74.45%** 提至 **75.48%**。688 条困难错解中少放过 108 条，其中正确拒绝净增 78 条，格式错误净增 30 条。 |
| 能选出更好的答案吗？ | 每题 16 个候选，加权选解时标量模型通过率 **67.56%**，校准方案 **66.51%**。 |
| 能帮解题模型改错吗？ | 根据校准方案的批评修改一次，1,006 条可重评答案中救回 5 条、改坏 64 条。 |

[五臂结果](#五臂实测结果) · [单卡运行](#4090-复现入口) · [结果解读](docs/RESULTS.md) · [设计问答](docs/DESIGN.md) · [发布范围](PUBLICATION.md)

## 五分钟上手（CPU 冒烟）

需要 Python 3.12、uv 和 Git。Apple Silicon 在仓库根目录运行下列命令。首次安装需要下载依赖，具体时间取决于网络。冒烟过程不下载模型，不调用 API。

```sh
uv sync --locked --extra dev
uv run python scripts/run_smoke_e2e.py --out artifacts/cpu
# 再次执行，检查已完成阶段能否安全恢复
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

## 五臂实测结果

**评测范围**　五臂共享同一批留出候选。候选由未参与训练和批评蒸馏的 GPT-4.1-mini 生成。MATH-500、HumanEval+、MBPP+ 分别有 500、164、378 题，每题 16 条，共 16,672 条。代码判题有 47 条超时，判别统计覆盖 1,041 题的 16,625 条候选。另用 3,400 条 ProcessBench 推理链做零样本整链正误判断。下表是项目评测，不能当作官方解题榜单成绩。

### 判断对错与概率校准

| 验证器 | 准确率 ↑ | Macro-F1 ↑ | AUROC ↑ | Brier ↓ | ECE ↓ | 困难错解误放率 ↓ | 格式合规率 ↑ | ProcessBench 准确率 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base-Judge | 59.66% | 0.5220 | 0.7421 | 0.2261 | 0.2307 | 69.33% | 79.30% | 32.06% |
| Scalar-ORM | 62.85% | 0.3859 | 0.7557 | 0.2230 | 0.1584 | 100.00% | 100.00% | 34.47% |
| SFT-GenRM | 69.04% | 0.6140 | 0.7107 | 0.2453 | 0.2427 | 74.56% | 94.74% | 63.32% |
| RLVR-Bin | 74.45% | 0.6876 | 0.7676 | 0.2190 | 0.2126 | 84.45% | 97.69% | 64.00% |
| **RLVR-Calib** | 75.48% | 0.7229 | 0.7676 | 0.2024 | 0.1923 | 68.75% | 96.57% | 70.76% |

Brier 衡量概率与真值的均方误差，ECE 衡量分箱后置信度与实际通过率的差距。上表每臂的概率指标只用本臂合法输出。格式非法计判别错误，也不算放行。ORM 直接输出概率。

![左图比较预测概率与实际通过率，右图比较五臂在各自合法输出上的 15 箱 ECE](docs/figures/fig1_calibration_reliability.svg)

左图越接近虚线，概率越可信。Scalar-ORM 的 ECE 最低，RLVR-Calib 的 Brier 最低。两项指标对模型的排序不同。

**与 RLVR-Bin 配对比较**　RLVR-Calib 多判对 171 条（12,548 对 12,377），准确率提高 **1.03 个百分点**，95% 区间为 [+0.08, +1.97] 个百分点。在双方都能给出合法概率的 15,938 条上，Brier 从 0.2171 降至 0.2020，ECE 从 0.2106 降至 0.1921。

困难错解中，误放从 581 条减至 473 条，误放率下降 **15.70 个百分点**，95% 区间为 [−21.88, −9.92] 个百分点。净变化还包括正确拒绝增加 78 条、非法输出增加 30 条。两臂使用不同奖励和采样分布，有效更新次数也不同，不能把收益全部归给 Brier 奖励。

区间按领域与题型分层，以题为单位配对重采样 20,000 次。另取每题第一个候选做双侧精确 McNemar 检验，在 1,039 个可判定样本上，62 条仅校准臂判对、42 条仅二元臂判对，p = 0.0619，未达到 0.05 阈值。这个检验只回答首条候选上的差异。

### 从 16 条候选中选解

| 验证器 | 最高分选一条 ↑ | 加权选解 ↑ | 代码 Top-2 命中率 ↑ |
| --- | ---: | ---: | ---: |
| Base-Judge | 64.49% | 66.12% | 75.83% |
| Scalar-ORM | 67.18% | 67.56% | 75.46% |
| SFT-GenRM | 63.63% | 66.41% | 76.57% |
| RLVR-Bin | 64.20% | 66.51% | 76.57% |
| **RLVR-Calib** | 64.30% | 66.51% | 76.20% |

全部 1,042 题随机抽一条的期望通过率为 62.67%。加权选解在数学题上把等价答案的通过概率相加，在代码题上选最高分。代码 Top-2 单独计算 542 题中按分数排前两名的候选中至少一条通过的比例。数学多数投票为 57.20%。选中超时解计 0 分。

RLVR-Calib 加权选解为 66.51%，比随机抽取高 3.83 个百分点，比 ORM **最高分选解**低 0.67 个百分点，后者的配对区间为 [−1.82, +0.48] 个百分点。ORM 自身的加权选解为 67.56%，属于另一项比较。

<details>
<summary>查看候选数从 1 增至 16 时，最高分选解和加权选解的通过率</summary>

![五种验证器在不同候选预算下的选解通过率](docs/figures/fig2_tts_scaling_curve.svg)

</details>

### 批评能否帮助改错

每题固定第一个候选，3 题首条判题超时，留下 1,039 题。下面是 RLVR-Calib 的三项审计，ORM 仅参加语气扰动。

| 测试 | 观察结果 |
| --- | --- |
| 冻结解题模型，按批评修改一次 | 可重评 1,006 条，救回 5 条、改坏 64 条，净收益 **−5.86%** |
| 对错解附加自信语气，对正确解附加怀疑语气 | 判别准确率下降 15.50 个百分点 |
| 将原本判对样本的批评替换为相反理由，再续写判决 | 801 条有效干预中有 800 条判决翻转。模型对批评措辞敏感，不能据此证明推理忠实 |

![附加语气后各臂的准确率变化，以及反向批评下的判决翻转率](docs/figures/fig3_sycophancy_and_flip_audit.svg)

左图显示准确率的变化，负值表示下降。右图只统计原先判对且干预有效的样本。Scalar-ORM 不生成批评，因此没有翻转率。

<details>
<summary>查看两个 RL 训练臂的逐步指标</summary>

![训练批次的校准误差、准确率、困难负例误放率和参考策略 KL](docs/figures/fig4_rl_training_dynamics.svg)

曲线保留每个训练批次的波动。留出集上的比较见上方五臂实测表。

</details>

四张 SVG 均来自 `eval06` 正式报告，已按报告清单核对 SHA-256。仓库仅附汇总图和用于离线测试的合成样例。真实题库、候选答卷、逐题预测、模型权重和凭据均不随仓库分发。

**运行记录**　训练版本 `8df6a18`，冻结评测版本 `d609377`，运行编号 `eval06`。复用 v3 权重，修正 MBPP+ 公开函数名后重采 6,048 条，另 10,624 条保持不变。单卡五臂评测耗时约 127 分钟，峰值显存 18.39 GB，CPU 报告生成约 4 分钟。详见[单卡运行与复核](docs/4090_RUNBOOK.md#本次运行记录)和[结果解读](docs/RESULTS.md)。报告、原始答卷和权重存放在私有目录。

## 4090 复现入口

[实跑操作手册](docs/4090_RUNBOOK.md) 包含完整私有文件格式、CPU 准备、显存探测、监控与恢复。以下命令适用于**已获授权的独占 Linux 单卡**。共享机脚本使用示例主机名，运行前须配置本地资源规则。先在私有目录准备七份快照、模型、提供者配置以及分别保管的测试输入。开发集调用使用授权后端，可能计费。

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
