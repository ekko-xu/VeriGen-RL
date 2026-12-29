# Phase 2 数据管线

本阶段把公开题面转成带独立判定的候选池，再筛出可供监督微调的批评。验收使用合成数据。内置样例的 `run_manifest.json` 固定为 `synthetic_smoke`，即使换成真实后端也不能进入正式结果表。完整七来源的数据准入见 [架构协议](ARCHITECTURE.md)。这里不执行训练或盲测。

## 离线复现

```sh
uv sync --locked --extra dev
uv run pytest -q
uv run python scripts/phase2_smoke.py --output-dir artifacts/phase2 --verify-resume
```

在 Linux CPU 上还可以测一次真实的 Transformers 解码。下面的命令会在临时目录创建随机权重的单层 Qwen3，再通过本地文件接口加载。用同一种子并发提交两次，核对输出与 token 数。它只检查解码接口，和 24 题模拟候选池分开。

```sh
uv sync --locked --extra dev --extra cpu
uv run --extra cpu python scripts/phase2_smoke.py --output-dir artifacts/phase2 --verify-resume --check-transformers
```

macOS 直接使用第一组命令，在最后一行加 `--check-transformers`。两种环境都不需要预训练权重。建议 Linux 运行时把源码与解释器挂成只读，禁网、清空凭据、不挂载 GPU，只允许写临时目录和专用输出目录。Python 判题仍需独立子进程和系统调用过滤。

验收的公开题面共 24 条，训练 16、验证 4、留出 4。生成器只收到前 20 题，每题每路 5 次。两路异步 mock 的输出和计费字段用于验证协议，模拟 token 数按空白分词，不适合估算真实成本。候选由 Phase 1 判题器实际执行和打标。额外构造 2 条扰动，均不得混入主采样或默认蒸馏。

`--verify-resume` 用临时目录启动新进程，在提交第 12 条候选响应和第 9 条教师响应后分别强制退出。恢复时应分别只补 188 和 151 次调用。脚本逐一比较分割、候选、训练和验证批次、拒绝记录及 SFT 等 17 个文件的 SHA-256。完整重放必须零新请求。另将留出题原文和只改 1/10 词的版本分别植入训练池，要求两次都抛出异常，且各自只命中一对。失败回执与干净数据的回执分开保留。

## 题面、缓存与隔离

调用 `build_dataset(out, fixture=True)` 只使用内置样例。标准模式调用 `build_dataset(out, cache_dir=private, offline=True, seed=0, val_fraction=0.1)`。默认离线，私有目录默认为 `~/.cache/verigen-rl/`，必须位于输出目录外。缓存文件每行一个原始字段字典，UTF-8 JSONL。配置接受的来源如下，行数是适配器的校验条件。

| 文件 | Hugging Face 数据源 | 读取范围 | 题面字段 | 预期行数 |
| --- | --- | --- | --- | ---: |
| GSM8K.jsonl | [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) | main / train | question | 7473 |
| MATH.jsonl | [SevenAIGmbH/MATH-lighteval](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval) | default / train | problem | 7500 |
| MBPP.jsonl | [google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp) | full / train | text | 374 |
| MATH-500.jsonl | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | test | problem | 500 |
| ProcessBench.jsonl | [Qwen/ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) | gsm8k、math、olympiadbench、omnimath 合并 | problem | 3400 |
| HumanEval+.jsonl | [evalplus/humanevalplus](https://huggingface.co/datasets/evalplus/humanevalplus) | test | prompt | 164 |
| MBPP+.jsonl | [evalplus/mbppplus](https://huggingface.co/datasets/evalplus/mbppplus) | test | prompt | 378 |

只有显式传入 `offline=False` 才会通过 Hub 解析缺失来源的 revision，调用 `datasets.load_dataset(..., streaming=True)`，并写入快照和 `*.source.json`。存在来源回执时复核仓库和文件 SHA-256。手工准备的离线快照按文件内容寻址，须另行核实来源。来源版本、配置或行数变化应重新审核，不能用缺失的保留集启动训练。首次取数应在隔离的数据准备环境进行。留出侧仅写公开题面和定位字段，不把解答、私测或 ProcessBench 步骤标签写入本项目缓存。ProcessBench 的同题多解可留在同一个 test 池。

- 先按题族划分。默认以规范题面摘要为题族，已知变体可以携带统一的 `family_id`。MBPP 和 MBPP+ 使用同一整数任务编号建立题族。每个开发来源按种子和题族摘要稳定排序后抽验证族，跨来源共享题族也只进一个切分。
- 三个公开文件均是 [ProblemRecord](records.schema.json) JSONL。训练与验证的 `AnswerKey` 只放在返回的 `DatasetBundle.keys` 内。GSM8K 取末尾数字答案，MATH 保留含最终答案的参考解。MBPP 的 `test_list` 为基础层，优先使用 `challenge_test_list` 作增强层，缺失时留出最后一条断言作第二层。由此定义的困难负例只用于开发，不能报告为官方 EvalPlus 增强测试结果。
- `assert_zero_leakage(train, val, test)` 使用 NFKC、大小写折叠、空白归一后的 SHA-256，以及字符 5-gram 集合 Jaccard，达到 0.80 即阻断。额外检查同题号、同题族，以及至少 10 个词、总词数相等且按位置替换不超过 10% 的样本。长度不足 5 个字符的题面阻断复核。检查 train 与 val、train 与 test、val 与 test，回执包含数据与守卫指纹，详见[防泄漏门禁](ARCHITECTURE.md#6-防泄漏门禁)。
- 构建失败时不发布新切分。对 `split_audit.json` 的 `blocked_family_sha256` 进行独立复核后，向新构建传入 `exclude_families=frozenset(已审核的开发侧题族摘要)`。保留集不可删减。每次候选生成和教师蒸馏都重做审计并核对磁盘文件。规则未命中仍不能排除翻译、深度改写或预训练污染。

## 接入生成器与教师

[生成器接口](../src/verigen_rl/data/generators.py) 统一接收 `generate(prompt, seed=...)`。开发候选和教师可用 DeepSeek 或本地 vLLM，OpenAI 主机只允许显式授权的隔离评测采样。三者的协议适配使用 `OpenAICompatibleGenerator`，base URL 要包含服务的版本前缀，不含 `/chat/completions`。命令行按阶段复用 `httpx.AsyncClient`。YAML 仅用 `key_env` 引用环境变量名，禁止在 URL 或配置写入密钥。服务缺少 token 用量时直接报错。远端对 seed 的支持因服务而异，可按端点调整 `send_seed`、`send_temperature` 和 `token_field`，详见[方案 A](4090_RUNBOOK.md#方案-a-的离线检查和执行顺序)。本地模型使用 `TransformersGenerator(model_path=..., device="cpu", generator_id=..., revision=...)`，也支持 CUDA。只读本地文件，禁用远端模型代码，同一进程的本地采样串行保护随机数状态。

下面的函数接收已配置的模型对象。真实网络请求需要单独授权和预算，示例不会自行启动服务。

```python
from pathlib import Path
from verigen_rl.data import (
    BalancedGroupSampler, build_candidate_pool, build_dataset, distill_sft,
)

async def prepare(out: Path, private: Path, generators, teacher, unseen_ids):
    data = build_dataset(out, cache_dir=private, offline=True)
    pool = await build_candidate_pool(
        data, generators, out, samples_per_generator=5, concurrency=4,
        max_perturbed=0, held_out_generators=frozenset(unseen_ids),
    )
    train = [r for r in pool if r.problem.split == "train"]
    val = [r for r in pool if r.problem.split == "validation"]
    batch = BalancedGroupSampler(train, seed=0).sample(40)
    dev = BalancedGroupSampler(val, seed=0).sample(20)
    report = await distill_sft(data, train, teacher, out, attempts_per_candidate=1)
    return batch, dev, report
```

1. 采样前先用本地数学判题器检查每条金标是否可判，用隔离执行器检查 MBPP 参考实现能否通过两层测试。失败的题族列入 `reference_audit.json` 并停止，需复核判题能力及样本选择偏差。内置代码样例只有两层断言，无参考程序。禁止把环境异常或不支持的金标批量标为负例。
2. 题面与输出要求进入生成提示，代码题可带公开函数名。题号、生成器标识和版本、提示、采样位置及种子决定候选 ID。请求并发有上限，结果按任务顺序落盘。正式入口对照生成器和教师的注册 ID 与 API 模型名，检查与未见生成器的隔离。别名背后的真实模型仍须在调用前核实。代码候选可带一组完整 Python Markdown 围栏。超时独立记录，不进入训练批次和蒸馏。
3. 数学候选须先被独立判错，结尾有且仅有一处可提取的盒装答案，且去掉首尾空白后的长度达到本切分内非超时数学候选的中位数。此外还须满足下列条件之一。同一错答的票数达到 `min(3, n // 2 + 1)`，或存在可核对的局部整数加减乘错误。这里 n 为同题全部非超时样本数，含正确样本。比如 [10 条中同一错答出现 3 次即可达到票数要求，出现 2 次不够](../tests/test_hard_negatives.py)。普通分数和小数先归一，复杂符号按文本比较。局部检查不覆盖一般证明。扰动默认关闭，开启后只改训练集正确解的一处整数计算结果和最终答案，重新判错，并保存 `parent_id` 与 `perturbed_hard`。计费只算自然请求。
4. 每次抽取按 PASS、HARD_FAIL、EASY_FAIL 的 50%、35%、15% 分配，非 20 倍数用最大余数法。在每个标签内优先补足样本较少的生成器。跨批次无放回，库存不足先报错。主实验只用 `natural_hard`，训练消融可传 `allow_perturbed=True` 补缺。每条入选题解是一个未来 RL 组的输入，组内多次验证留给训练阶段。
5. 教师只看训练题面与候选解。蒸馏核对完整候选池摘要和逐条成员关系，拒绝验证集、留出题、重复 ID、伪造判定和被修改的私有金标。每次尝试依次检查 XML 合约、方向、泄露答案或测试的话术、模板与重复。数字归一后跨题族复用同一批评骨架，整组拒绝。同题重复只留第一条，每条候选最多选一条。模式匹配无法保证批评推理正确或排除所有隐晦的答案暗示，真实数据仍需人工抽检。

## 产物与恢复

| 文件 | 核查内容 |
| --- | --- |
| `run_manifest.json`、`split_audit.json` | 仅供数据准备的清单、三个切分的有序摘要、门禁版本、命中与未决项 |
| `ledger.sqlite`、`pool_config.json`、`teacher_config.json` | 独立阶段的请求记录和配置，含私有输入的摘要，不存 API 密钥 |
| `candidates.jsonl`、`pool_receipt.json` | 题面、候选、温度、输入和输出 token、判题标签、来源、父候选与有序内容摘要 |
| `balanced_train.jsonl`、`balanced_val.jsonl`、`balance_report.json` | 冒烟脚本选出的批次、各标签配额、生成器分布、困难来源与选中 ID 摘要 |
| `distill_attempts.jsonl`、`sft_traces.jsonl` | 每次原始尝试、拒绝原因、独立真值与已接收的 VerifiedTrace，按证据摘要关联 |
| `sft_train.jsonl` | 仅 user 和 assistant 两条消息，供后续监督微调使用 |
| `distill_report.json` | 分母为教师尝试次数，另列被排除的候选数，按领域、判题标签、生成器及困难来源分桶 |
| `acceptance.json`、`injected_*.json`、`tiny_qwen3.json` | 可选的双阶段恢复、泄漏注入与本地解码回执 |

同一运行目录只允许一个 SQLite 写入进程。每次响应先提交，判题结果另行提交，完整快照通过临时文件替换。重跑时复用已提交响应，并按同一顺序重建文件，不追加旧记录。进程若在外部服务已计费但本地响应尚未提交时崩溃，该请求可能重发，无法保证第三方恰好计费一次。改动数据、私有金标、代码、模型版本或采样方案时用新目录，正式命令恢复时也要使用原 YAML，包括并发数。运行清单绑定数据准备代码，候选和教师各自保存完整的阶段配置。原始响应、私有缓存、测试题面和运行目录均不可提交到仓库。
