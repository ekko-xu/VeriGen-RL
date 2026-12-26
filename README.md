# VeriGen-RL

给定一道数学题或编程题和一份候选解，验证器要解释问题、判断能否通过，并估计通过概率。项目计划比较五种验证器，研究校准能否帮助选解，批评能否帮助改对答案。

**当前为 Phase 3。** 已可在 Apple Silicon CPU 上运行真实微型 Qwen2 的标量奖励模型、批评 SFT 与两种在线 RLVR 更新。单卡 4090 具备独立的 BF16 配置，完整 4B 训练和峰值显存尚未上卡验证。没有正式基准成绩。

## 安装与验证

Python 3.12 和 uv。在 Apple Silicon macOS 上从仓库根目录运行以下命令。首次安装需要获取 Python 依赖，本地测试不访问模型或基准数据。

```sh
uv sync --extra dev
uv run pytest -q
uv lock --check
uv run ruff check src scripts tests
uv run ruff format --check src scripts tests
```

Python 判题进程在 macOS 依赖系统 `libsandbox`，在 Linux 依赖 `libseccomp.so.2`（Debian/Ubuntu 的 `libseccomp2`）。缺少系统隔离能力时会停止。测试启用警告即失败，可用 `uv run pytest -q -rs --hypothesis-show-statistics` 查看属性测试的生成次数。

Linux 上测试不需要 CUDA。两种 Linux extra 互斥，安装和运行时都要保留对应的 extra。例如 Linux CPU 使用下表安装命令后，执行 `uv run --extra cpu pytest -q`。

| 目标 | 安装命令 | PyTorch 来源 |
| --- | --- | --- |
| macOS arm64 CPU | `uv sync --locked --extra dev` | PyPI 原生轮子 |
| Linux x86_64 CPU | `uv sync --locked --extra dev --extra cpu` | PyTorch CPU 索引 |
| Linux x86_64 RTX 4090 | `uv sync --locked --extra dev --extra gpu` | PyTorch cu128 索引，另装 bitsandbytes |

依赖分流遵循 [uv 的 PyTorch 配置](https://docs.astral.sh/uv/guides/integration/pytorch/)。驱动兼容、训练数值和 24 GB 显存峰值仍须在目标机器实测。

## 在 Mac CPU 上运行五臂冒烟

```sh
uv run python scripts/train.py --profile smoke --out artifacts/phase3
uv run python scripts/train.py --profile smoke --out artifacts/phase3 --resume
```

默认先用合成数据构建经过审计的候选池。Arm 0 只做验证集二选一检查，Arm 1 至 4 各执行两步。汇总见 `artifacts/phase3/run_summary.json`。模型为随机初始化的真实 Qwen2，CPU 冒烟使用 XML 语法约束。所有产物固定标为 `synthetic_smoke`。无需下载预训练权重。

[Phase 3 运行手册](docs/PHASE3.md) 包含独立训练、4090 部署、可选 vLLM、显存测试、验证口径和 checkpoint 恢复方式。

## 在 CPU 上复现数据管线

```sh
uv run python scripts/phase2_smoke.py --output-dir artifacts/phase2 --verify-resume
```

这条命令不联网。24 道合成题按训练 16、验证 4、留出 4 划分。两路模拟生成器只回答前 20 题，Phase 1 判题器实际执行判题。脚本还会在临时目录分别中断候选采样和教师蒸馏，比对恢复前后的文件，并独立注入原题与改写题。复用输出目录可检查已有记录。

先看 `acceptance.json`、`split_audit.json`、`balance_report.json` 和 `distill_report.json`。所有产物均为 `synthetic_smoke`。真实数据适配、离线缓存格式、教师接入和限制见 [Phase 2 数据管线](docs/PHASE2.md)。

## 用一份错误答案检查奖励

```python
from verigen_rl.verifiers import verify_code, verify_math
from verigen_rl.rewards import (
    binary_reward, calibrated_brier_reward, localization_bonus,
    parse_genrm_output, verify_strict_propriety,
)

assert verify_math(r"由此得到 \boxed{\frac{1}{2}}", "50%")
result = verify_code(
    "def magnitude(x): return x",
    base_tests=["assert magnitude(3) == 3"],
    plus_tests=["assert magnitude(-2) == 2"],
)
assert result == "HARD_FAIL"

xml = """<verification>
  <critique>函数直接返回输入，没有处理负数输入时应当取相反数的情况。</critique>
  <verdict>FAIL</verdict>
  <confidence>0.1</confidence>
  <first_error_step>0</first_error_step>
</verification>"""
output = parse_genrm_output(xml)
assert binary_reward(output, label=0) == 1.0
assert calibrated_brier_reward(output, label=0) == 0.995
assert localization_bonus(output) == 0.0
assert localization_bonus(output, first_error_step=0, weight=0.05) == 0.05
assert verify_strict_propriety()
```

示例中函数通过正数测试，却没有正确处理负数，所以它是困难负例。判断里的 0.1 表示候选解有 10% 的概率通过。未提供首错金标时定位奖励为零。将判断改为 `PASS` 而保留 0.1 会触发格式错误。可直接向两种奖励函数传入 XML，格式错误都返回 −1。

## 使用边界

- 数学判题支持精确分数、常见 LaTeX、实数表达式、有限集合和单变量不等式。符号超时抛出 `TimeoutError`。不支持的语法可能被判错，不能直接当作通用数学证明工具。
- Python 基础层与增强层分别在受限子进程中运行。传入可信的 Python 断言，且两层都要执行断言。返回 `PASS`、`EASY_FAIL`、`HARD_FAIL` 或 `TIMEOUT`。只适用于本地受控算法题。macOS 通过监测驻留内存和复核峰值限额，无法阻止瞬时超量分配。请阅读[隔离边界](docs/ARCHITECTURE.md#代码验证器)。
- 记录协议已升级到 v0.3，生成候选记录温度、输入和输出 token 数。XML 必须有单一 `verification` 根节点，批评至少 15 个可见字符。首错步可省略，序号从 0 开始，`NONE` 表示明确无错。默认 `w_fp=0`，开启误放惩罚后不再保证严格适当性。

[架构与实验协议](docs/ARCHITECTURE.md) · [协作规则](AGENTS.md) · [数据契约](src/verigen_rl/schemas/records.py) · [JSON Schema](docs/records.schema.json) · [测试](tests/)

修改契约后执行 `uv run python scripts/export_schema.py > docs/records.schema.json`，再运行测试核对版本。
