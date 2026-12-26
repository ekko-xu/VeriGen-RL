# 4090 实跑操作手册

适用范围是单张 24 GB RTX 4090。先把输入、沙箱、模型和预算准备好，再做一次真实显存探测。**真实 4B 训练、目标卡显存和耗时尚未验证。** 下列脚本不会申请 Colab。

## 1. 私有目录与离线检查

Linux x86_64 需要 Python 3.12、Git、uv、libseccomp 和可用的 NVIDIA 驱动。准备一个仅本人可进入的外层目录，把本地 Git 工作树放在其下。源码和工作数据分开放，运行目录不可提交。以下 Bash 命令从工作树根执行，`W` 指向独立专用目录。不要对已有共享目录执行权限修改。

```bash
set -euo pipefail
umask 077
export W="$HOME/private-run"
export R="$W/run" M="$W/model" H="$W/holdout"
mkdir -p "$W" "$R" "$W/sources" "$H"
ls -ld "$W" "$R" "$H"
git status --short
git rev-parse HEAD
df -h "$W"
uv sync --locked --extra dev --extra cpu
uv run --extra cpu python scripts/run_smoke_e2e.py --out "$W/check"
uv run --extra cpu pytest -q
```

三个目录均应归本人且权限 0700。检查 CPU 输出的 `build-report/report.md` 带完整合成水印。正式运行使用全新 `$R`。不要拷贝冒烟数据作为正式输入。服务器有多个 Python 环境时，可把独立 CPU 虚拟环境放在 `$W` 下，用该环境的 Python 替代下文 CPU 命令的 `.venv/bin/python`。

## 2. CPU 数据准备

1. `$W/sources` 存放 [七份输入](PHASE2.md)。每份 `名称.jsonl` 旁放同名 `名称.source.json`，包含真实 `repo`、40 位十六进制 Hub `revision` 和原始 JSONL 的 `sha256`。默认离线。若已获下载许可，首次准备可在子命令之前加 `--fetch`，只填补缺失来源。保留题缓存不含判题答案。
2. `$M` 放 Qwen3-4B-Instruct-2507 的可信本地快照，含配置、tokenizer、模板和 safetensors 全部分片。记录获取的版本与来源。预检会计算内容摘要，不下载模型。不要把模型目录写进 Git。
3. `$W/providers.yaml` 放已授权的服务标识与真实版本号。下例为**结构示意**，端口、模型与版本均须由已有服务提供。实际服务必须与相应身份一致。训练可使用支持 Chat Completions 的 HTTPS 服务或回环端点。需要凭据时只写 `key_env: DEEPSEEK_API_KEY` 等环境变量名。采样按每题每路 5 次计，预先核算请求量与计费；未获服务授权时停在数据准备。

```yaml
samples: 5
dev_limits: {MBPP: 374, MATH: 800, GSM8K: 300}
distill_limit: 2000
held_out: [solver-ood]
generators:
  - {generator_id: solver-a, model: solver-a, revision: SNAPSHOT_A, base_url: "http://127.0.0.1:8001/v1"}
  - {generator_id: solver-b, model: solver-b, revision: SNAPSHOT_B, base_url: "http://127.0.0.1:8002/v1"}
teacher: {generator_id: teacher, model: teacher, revision: SNAPSHOT_T, base_url: "http://127.0.0.1:8003/v1"}
ood: {generator_id: solver-ood, model: solver-ood, revision: SNAPSHOT_OOD, base_url: "http://127.0.0.1:8004/v1"}
```

两个可选上限省略或写 `null` 时使用全量。先对三池做完整泄漏审计，公开切分文件始终保留全部合规题。`dev_limits` 按数据集限制训练和验证合计题数，未列的数据集不限。先按切分比例分配名额，再按题族哈希顺序取整族，不拆族、不补重复题，实际数量可能更少。`reference_audit.json` 绑定所选题号的有序摘要和数量。训练和恢复时重审三池，重建所选题、每个采样位置和教师请求，逐项比对 SQLite 和文件。

`distill_limit` 只限制教师看到的训练候选数，排除超时，主实验排除扰动。按 PASS / HARD_FAIL / EASY_FAIL 的 50% / 35% / 15% 分配，在每类中均衡生成器。某类不够时，蒸馏把剩余名额按权重分给有库存的类别，实际分布见 `distill_report.json`。Arm 4 仍严格要求库存。各数据集上限与蒸馏上限都须为正整数，随采样和蒸馏配置写入 JSON、SQLite 和阶段摘要。开始采样后改任一预算必须开新运行目录。

```bash
prep=(.venv/bin/python scripts/run_4090_pipeline.py --run-dir "$R" --cache-dir "$W/sources" --providers "$W/providers.yaml")
"${prep[@]}" prepare-data
cat "$R/data/split_audit.json"
"${prep[@]}" sample-pool
cat "$R/data/pool_receipt.json"
"${prep[@]}" distill-sft
cat "$R/data/distill_report.json"
```

泄漏检查有命中时保留失败记录，人工审核后只能剔除训练侧题族。将经核查的 family_id 或其 SHA-256 放入私有 JSON 数组文件，用**新运行目录**，三条命令均在子命令前加 `--exclude-families 文件路径`。参考解不受支持时查看 `reference_audit.json`。拒绝率为 100%、训练集无正例或无负例、自然困难错解库存不足时先查分布与判题器。禁止降低阈值、复制候选或把合成测试当增强测试。

## 3. 隔离测试输入

模型配置、训练数据、提示和干预规则冻结后再封存外部评测包，不让训练命令读取其中标签。三个 UTF-8 JSONL 的题号须精确匹配 `$R/data/test.jsonl`。每个 key 的来源与官方版本要另行留证。仓库不分发正式题解。完成 `prepare-data` 后即可在获准的机器上单独导出判题键，训练代码不导入导出器。只在私有 `$H` 取回评测字段，不调用推理服务。

```bash
umask 077
.venv/bin/python scripts/export_holdout_keys.py --run-dir "$R" --sources-dir "$W/sources" --holdout "$H"
```

`$R`、`$W/sources` 与 `$H` 归本人、权限 0700。导出目标须在仓库外，和运行目录、来源目录相互独立。有完整原始下载文件时可加 `--offline`。入口核对固定版本、文件摘要和题面投影。两份 HF 官方代码集把断言合并在 `test` 字段，按 [EvalPlus 官方发布包](https://github.com/evalplus/evalplus) HumanEvalPlus v0.1.10 与 MbppPlus v0.2.0 的基础输入逐项识别，保留 HF 全部断言。基础层和增强层分别在沙箱执行。数学答案自检，ProcessBench 保留步骤顺序及首错下标。缺项或参考程序失败时保留私有诊断，不发布判题键。成功后检查 `export.json`，含两份文件的摘要、覆盖和适配说明。已有成功文件不得覆写。

导出兼容性检查给每个参考程序 120 秒、512 MiB，组合列表特例为 1,536 MiB。候选仍按原来的 3 秒、256 MiB 判题。大用例可能超时或超内存，须在正式运行前核查，超时不得充当负例。一个参考程序的动态求值已替换为受限整数运算，另有多根、复数及官方增强输入为空的适配。后者采用 HF 的另一条独立官方断言。此检查不产生官方 EvalPlus 成绩。

| 文件 | 格式与数量 |
| --- | --- |
| `$H/keys.jsonl` | 每题一行，共 1,042 行。MATH-500 提供 `problem_id,answer`。HumanEval+、MBPP+ 提供 `problem_id,base_tests,plus_tests`，两层都是可独立运行的 Python 断言字符串列表。按需给 `entry_point`。须在可信参考解上复核兼容性。 |
| `$H/pool.jsonl` | 每题 16 条，共 16,672 行。遵循 [CandidateSolution](../src/verigen_rl/schemas/records.py)，slot 即 `sample_index` 从 0 到 15，ID 唯一，带真实版本、正的 token 用量与温度。禁止提供预判标签。 |
| `$H/process.jsonl` | 每个 ProcessBench 记录一条，共 3,400 行。仅 `problem_id,solution,first_error_step`。无错为 −1，有错给从 0 开始的首错位置。只做整链是否有错的零样本判断。 |

```bash
.venv/bin/python scripts/prepare_holdout.py --run-dir "$R" --holdout "$H"
```

上面是默认的离线核验。如果缺少候选池且**已另行授权**使用本机已运行的未见生成器，可在同一命令后加 `--sample --providers "$W/providers.yaml"`。仅支持显式回环 IP，不外发测试题。不要在共享卡上私自部署采样服务。入口会核实判题键和 OOD 身份，再生成或复核 `$H/manifest.json`。真实导出不一致必须停止。

## 4. 选择启动方式

### SHARED 共享机

只允许上海时间 **00:00 当分钟** 启动以下控制器。先确认 `$W` 是仓库父目录，均为本人私有 0700，运行目录、模型、测试包均已就绪。取上述 CPU 准备阶段的同一份代码。将命令里的 uv 换成授权用户可执行文件的绝对路径。不要在白天额外同步 GPU 环境或占卡预检。

```bash
python3.12 scripts/shared_night.py --uv "$(command -v uv)" \
  --run-dir "$R" --model-path "$M" --holdout "$H" --min-disk-gib 40
```

- 只看物理 2、3，顺序选第一张空闲 4090。要求利用率为 0、已用显存小于 256 MiB、无计算 PID。取不到状态就不启动。没有空卡则当晚结束。安装后每个用卡进程还要重新核实空闲状态和物理 UUID，期间卡被占用就停止。
- 使用本人文件锁及真实进程名。空闲检测无法替代集群调度器的独占分配。工作盘与缓存盘各保留至少 40 GiB，数据盘最少 20 GiB。只清理能证明属于本项目的可再建缓存，保留权重、日志、账本及原始证据。
- 日志写在 `artifacts/shared-night/YYYY-MM-DD/`。05:53:30 开始给本次子进程组发送 TERM，15 秒后必要时强制终止。GPU 进程另有 05:55 截止保护。次日午夜重新检查空卡，用最近完整 checkpoint 恢复。避免手动启动重复工作。

### 其他已获授权的独占 Linux 4090

以下以物理 0 为例。共享机跳过本段。

```bash
export CUDA_VISIBLE_DEVICES=0
uv sync --locked --extra gpu
P=$(mktemp -d "$W/probe.XXXXXXXX")
.venv/bin/python scripts/preflight_4090.py --model-path "$M" --out "$P"
cat "$P/preflight.json"
job=(.venv/bin/python scripts/run_4090_pipeline.py --run-dir "$R" --model-path "$M" --preflight "$P" --holdout "$H")
"${job[@]}" train-arm --arm orm
"${job[@]}" train-arm --arm sft
"${job[@]}" train-arm --arm rlvr_bin
"${job[@]}" train-arm --arm rlvr_calib
"${job[@]}" eval-all
"${job[@]}" build-report
```

`eval-all` 自动建立没有训练更新的 Arm 0。各臂顺序加载。预检用合成的满长输入、真实 4B 权重和双 LoRA 做完整 8 × 2,048 压力探测。仅当设备、版本、配置、快照与 Git 提交一致，回执在 6 小时内，且三个显存读数均低于 20,000,000,000 字节，才放行长跑。需要检查 DeepSeek 凭据可加 `--need-key`。单独执行 `--checks-only` 要另用空目录，只返回静态状态。

## 5. 排期与止损

示例预算假定清理后 MBPP 剩 237 题，另取 MATH 800 题、GSM8K 300 题。候选请求共 1,337 × 2 × 5 = 13,370 次，教师每条一次，最多 2,000 次。若批评通过率为 25%，预计约 500 条通过，仍要检查去重、长度与类别。Arm 4 的 200 组至少需要 100 条通过、70 条自然困难错解和 30 条简单错解。OOD 单独需要 16,672 次回环调用。

假定生成和 OOD 每次输入 256 token、教师 1,024 token、输出每次最多 512 token，开发两阶段约需 547 万输入、至多 787 万输出 token。将每阶段输入和输出百万 token 数分别乘以后端对应单价再相加，另计重试。实际以用量账本为准。

以下是预算方法，**没有把估算当作实测**。先从实际日志取得吞吐再换算。请求耗时取决于服务限流，RL 的重试和输出长度也会改变总量。不能承诺一晚完成。

| 阶段 | 如何估时 | 立即检查的信号 |
| --- | --- | --- |
| 数据准备 | 本地缓存先预留 10–60 分钟，下载另计 | 来源数、overlap 为零、排除记录 |
| 候选与蒸馏 | 开发题数 × 生成器数 × 5 ÷ 每秒完成请求数，蒸馏用训练候选数 ÷ 教师吞吐。每 10 万次在 2 次/秒下约 13.9 小时 | API 额度、超时、重复率、拒绝原因、各桶库存 |
| OOD | 已有导出先预留 5–30 分钟做完整性校验。新采样为 16,672 ÷ 每秒完成请求数 | 来源隔离、16 个 slot、两层断言 |
| 预检 | 本地权重就绪后先预留 5–20 分钟，安装时间另计 | BF16、物理 UUID、梯度、allocated / reserved / 采样整卡峰值 |
| ORM、SFT | 各最多 500 步。用前 25 步含验证的耗时 × 20 估上限，早停可缩短 | 验证 loss、ECE、底座哈希、温度 |
| 两个 RL 臂 | 每臂 200 组。首 25 组含重试耗时 × 8。每组 8 条，最多 512 新 token/条 | 非有限梯度、全零优势占比、错误格式、硬负例误放率、KL |
| 评测 | 每臂先算 16,672 个候选和 3,400 个整链记录，再加 1,042 个压力测试、适用的修订和翻转。按首批实际每秒条数分臂估算 | 同一顺序和快照、超长、超时、各审计分母 |
| 报告 | 全量先预留 10–60 分钟 CPU，分块 Bootstrap 受核数和数组吞吐影响 | 五臂数据配对、不可定义区间数、模式和水印 |

每步训练写 `$R/armN/train.jsonl`，4090 配置每 25 步保存轻量适配器和恢复状态。非有限梯度、参考/底座哈希变化、泄漏、显存越线、计费异常应停止。连续无有效更新先检查格式与采样，不能把零更新的臂当作成功。整卡峰值来自阶段采样，可能漏掉瞬时占用。

```bash
tail -n 3 "$R/arm4/train.jsonl"
df -h "$W"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
```

已完成阶段按 SHA-256 复核并跳过。中断后用原参数复跑；损坏或换版本的产物要保留排查，另开目录。原始生成由 SQLite 缓存，评测逐条保存到 `.progress`。断电可能重做未提交的一步或最后一笔请求。最终读 `$R/build-report/report.md` 和 `statistics.json`。哈希能检查内容一致性，不能证明外部来源的真实性。
