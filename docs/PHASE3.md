# Phase 3 原生后训练引擎

## 运行方式

[训练入口](../scripts/train.py) 的默认配置只使用 CPU。以下命令从空目录启动，先构建合成题、执行沙箱判题、审核切分和批评，再运行五个臂。Mac 上不需要下载任何模型。

```sh
uv sync --locked --extra dev
uv run python scripts/train.py --profile smoke --out artifacts/phase3
uv run python scripts/train.py --profile smoke --out artifacts/phase3 --resume
uv run pytest -q
```

指定 `--data` 可以复用 [Phase 2](PHASE2.md) 的完整输出目录，包括 SQLite 账本。Linux CPU 请在安装和运行时加 `--extra cpu`。单臂运行可用 `--arm 0` 到 `--arm 4`。Arm 3 和 4 默认从同级 `arm2/` 读取监督微调结果，也可用 `--sft-dir` 指定。配置来自 [smoke](../configs/smoke/) 或 [4090](../configs/4090/) 中的 `armN.yaml`。自定义配置目录用 `--config-dir` 传入。

### 单卡 4090 部署

在有权使用的 Linux x86_64 主机上准备支持 BF16 和对应 PyTorch CUDA 轮子的驱动、[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) 本地快照、已审计的 Phase 2 运行目录。下列路径由运行者指定。入口只读本地文件，不自动联网。先用小步数检查数据、适配器、显存与日志。

```sh
uv sync --locked --extra dev --extra gpu
export CUDA_VISIBLE_DEVICES=0
uv run --extra gpu python scripts/preflight_4090.py --model-path /models/Qwen3-4B-Instruct-2507 --out runs/probe
uv run --extra gpu python scripts/train.py --profile 4090 --preflight runs/probe \
  --model-path /models/Qwen3-4B-Instruct-2507 --data /data/prepared \
  --out runs/4090-check --steps 2
```

通过目标机器检查后，在新目录运行默认配置。中断恢复用相同参数和输出目录，加 `--resume`。单卡 CUDA 配置强制只可见一张 GPU。两条 RL 路径按同一份 SFT 权重初始化。进入正常规模训练前须另行核对数据权利、版本、长度过滤、各桶库存和训练预算。

| 配置项 | CPU 冒烟 | 4090 预设 |
| --- | --- | --- |
| 底座 | 随机 Qwen2，2 层、hidden 64、词表 256 | 本地 Qwen3-4B-Instruct-2507，SDPA |
| 底座精度 | FP32 | BF16 |
| LoRA 秩与 alpha | 4 / 8 | 32 / 64 |
| 总长度上限、生成上限 | 1024 / 11 | 2048 / 512 |
| 同题解采样数 G、回放微批 | 8 / 4 | 8 / 1 |
| ORM 和 SFT 各自步数 | 2 | 500 |
| 每个 RL 臂的组数、每组更新轮次 | 2 / 1 | 200 / 2 |
| 评估与恢复点间隔 | 每步 | 每 25 步及最后一步 |

`--steps` 在监督阶段表示训练样本数，在线阶段表示组数。一次有效组可做多次更新。零优势组耗尽重试后不会调用优化器。以汇总中的 `updates` 为实际更新次数。Arm 4 按 50% 通过、35% 困难负例、15% 普通负例的目标比例无放回抽组。小样本用最大余数法取整，库存不足会明确报错。

**单卡验收边界**　共享冻结底座可以省去第二份完整模型权重。参考适配器、KV 缓存、梯度、优化器和临时张量仍然占用显存。每步的 `peak_vram_mb` 是训练进程自当前臂启动以来 PyTorch 分配峰值，按 MiB 计算。CPU 记 0。它不含独立 vLLM 进程或全部驱动开销。正式确认容量需要在目标卡测完整上下文、真实奖励分布和整卡峰值。合成数据或 tiny 始终标为 `synthetic_smoke`。正式五臂复现和 SHARED 夜间控制请走 [实跑手册](4090_RUNBOOK.md)，不要直接使用本节的单步调试命令。

## 数据与监督

1. [训练数据门禁](../src/verigen_rl/training/data.py) 在加载权重前复核三池 JSONL、SHA-256、题族、重叠数、判题回执、候选池封存摘要、教师 SQLite 原始响应和拒绝采样结果。恢复时重新检查。测试题只参与审计。超时、扰动和验证题都不进入训练。超出上下文预算的候选以 ID 记入 `overlength.json`，不裁掉题目条件或 XML 结束标签。
2. Arm 0 冻结底座，仅做验证集二选一检查。Arm 1 和 2 使用相同的已接收候选与顺序。每个训练样本只提供公开题面和候选解。教师响应只作 SFT 目标。LoRA 覆盖注意力 q、k、v、o 和 MLP gate、up、down 投影。底座冻结，适配器主权重与标量头用 FP32。梯度检查点采用非重入模式。
3. [Scalar-ORM](../src/verigen_rl/models/scalar_orm.py) 直接调用解码器，取最后一个 attention mask 有效的位置，用线性层产生一个 logit。训练用带 logits 的二元交叉熵，验证时在温度区间 [0.01, 100] 中求使验证损失最低的正温度。温度作为缓冲区随标量头保存。
4. [SFT](../src/verigen_rl/training/train_sft.py) 独立编码提示与目标，先校验教师完整 XML，只监督从 `<critique>` 到 `</confidence>` 的闭区间。外层根标签属于协议，首错步不参与此阶段监督。提示标签全部为 `-100`。位置 t 的目标由位置 t−1 的 logit 预测。测试验证对齐后被忽略的预测位置梯度严格为 0，最后一个提示 token 的输出仍须预测第一个目标，注意力也可将梯度传回上下文。
5. 验证集没有教师批评。Arm 0 和 2 使用固定的二选一提示，分别累加 PASS、FAIL 两个字符串的条件对数似然，再按二者的差计算通过概率。验证损失为二元负对数似然，ECE 用十个等宽区间。这里衡量方向判别，不能将其报告成自由生成 XML 中的置信度校准效果。监督臂用 `val_loss + ece_weight * val_ece` 选择最小值，默认 ECE 权重为 0.1。连续多次无改善触发早停，训练使用 AdamW、余弦学习率和全局梯度范数裁剪。

## 在线 RLVR

[在线训练](../src/verigen_rl/training/train_rlvr.py) 每组固定同一题和候选。默认 `hf_batched` 使用真实 Qwen KV 缓存，按温度 1、无 top-k 或 top-p 截断逐 token 抽样。CPU tiny 配置用小词表和 XML 语法约束，批评短语、PASS/FAIL 与候选概率分别由模型采样。判断与概率可相互矛盾，违规按 Phase 1 规则给 −1。受限分布在旧策略、参考和新策略回放中保持一致。实际 Qwen3 走无词表约束的自由生成。协议预填外层开始标签，在完整 `</confidence>` 边界补上固定根结束标签，不补写内容或改判。

- Arm 3 采用二元奖励，Arm 4 采用准确率与正权重 Brier 组合。可通过 `w_fp` 启用不对称误放扣分。该消融不保证严格适当性。
- [目标函数](../src/verigen_rl/training/grpo_loss.py) 默认 Dr. GRPO。组内优势为原始奖励减均值，默认不除以标准差。分母固定为 G 乘生成上限。`variant: dapo` 改为有效 token 总数。两者均用 [0.8, 1.28] 非对称裁剪。微批共享整组分母。KL 单独按有效 token 平均。`normalize_std` 可打开标准差归一化消融。
- 先在无梯度下缓存旧策略和冻结参考的采样位置概率。参考是同一底座上的第二份 LoRA，复制的是 SFT 入选权重。切换后在 finally 中恢复可训练适配器。禁用 LoRA 得到原始底座，无法替代 SFT 参考。
- 常数组显式置零优势，默认最多重试 4 次。最后仍退化时跳过整组，包括 PTX、KL、Adam 和学习率更新。诊断保留重试次数、被丢弃的输出、最终组奖励和采样 token 数。`ptx_weight` 大于零时，另用一条合格训练批评计算监督损失并累积梯度。
- 单次在线更新起点的新旧分布相同。中心化奖励可能使 loss 接近 0，仍能产生非零梯度。若 `policy_epochs` 大于 1，后续轮次继续使用该组采样时的旧策略概率，裁剪可能开始生效。诊断记录最后一轮的优化指标。

### 显存与数值检查

[分块算子](../src/verigen_rl/training/memory_ops.py) 使用自定义 autograd，反向重算当前块。采样只投影末位置，回放用 `logits_to_keep` 选择生成 token 对应的位置。CPU 的词表投影也按响应位置分段重算。BF16 路径只将小块提升至 FP32。旧策略和参考仅缓存 [N,T] 的已选概率。右侧 padding 在计算比率和指数前排除。

设 d 为参考 logprob 减当前策略 logprob。采样 k3 取 `expm1(d) - d`，方向为 KL(当前策略 ‖ 参考)。当动作服从当前策略且支持集一致时，它的期望等于该 KL。完整词表输入没有动作 ID 时，分块计算解析期望，供与朴素全 KL 做数值对照。单次采样估计存在方差，旧样本复用时也不保证无偏。

[显存测试](../tests/test_memory_ops.py) 跟踪算子分配与反向保留张量。[回放测试](../tests/test_rollout_replay.py) 检查 lm_head 实际投影宽度、因果错位、右侧填充、受限采样概率、LoRA 梯度与熵。[端到端测试](../tests/test_phase3.py) 检查底座/参考哈希、参数改变、重载误差、诊断字段、早停和断点恢复。

### 可选的 vLLM 顺序切换

给 RL 命令增加 `--vllm-python /path/to/separate-vllm-env/bin/python`。使用独立环境中与 CUDA、Qwen3 和 [LoRA 请求接口](https://docs.vllm.ai/en/stable/features/lora/) 兼容的 vLLM，避免覆盖训练环境的 PyTorch。该后端只支持单张可见 CUDA 卡。训练模型与优化器先卸载到 CPU，清理缓存并检查 GPU 残留，导出本组活动适配器。子进程加载本地底座与当前 LoRA，按 [SamplingParams](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/) 抽样并返回 token ID。子进程退出后才恢复训练张量。每组重启有加载成本，默认优先使用原生后端。跨引擎浮点差异可能使回放的旧概率与抽样分布略有偏差，真实后端须另行对照。

## 核查产物

| 文件 | 用途 |
| --- | --- |
| `run_summary.json`、`resume_run_summary.json` | 分开记录首次运行和恢复运行耗时及各臂结果 |
| `armN/run_manifest.json`、`config.json` | 数据摘要、配置及 SFT 父检查点的绑定，固定 smoke 模式 |
| `armN/train.jsonl` | 每步训练诊断、梯度、学习率、峰值和在线输出 |
| `armN/latest.pt` | 活动适配器、可选标量头与温度、优化器、调度器和历史。按安全权重模式读取 |
| `armN/best.safetensors` | 监督臂的最优验证检查点。RL 臂保留最近一个有效更新后的权重，不执行盲测选优 |
| `armN/summary.json` | 更新次数、底座和适配器哈希、导出摘要、tiny 重载误差 |

校准诊断只统计合法概率。格式错误计入准确率分母并单列失败率。当前组没有困难负例时 `fp_rate_hard` 为 null。整组都无合法输出时 `brier` 和 `ece_batch` 为 null。整组跳过时优化指标为 null，梯度范数为 0。原始响应和训练产物只留在受控运行目录，不能进入正式结果表。
