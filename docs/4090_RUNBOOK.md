# 4090 实跑操作手册

适用范围是单张 24 GB RTX 4090。先准备数据、沙箱、模型和预算，再做真实显存探测。下列脚本不会申请 Colab。

## 本次运行记录

2026-12-27 的 `eval06` 复用 v3 已训练权重。训练提交 `8df6a18`，评测提交 `d609377`。本次训练池、验证池和测试池按既定题族、精确哈希与 5-gram 规则审计，记录的跨池重叠数为 0。该检查不能排除所有语义改写或底座预训练时接触过的题目。

训练与评测提交号取自冻结回执。公开仓单独维护，已替换主机名及部分路径，不能用公开版提交号替换旧回执。

| 阶段 | 实测范围 | 耗时 | 峰值显存 |
| --- | --- | ---: | ---: |
| v3 压力探测 | 真实 4B，合成输入，BF16 双 LoRA，序列长 2,048，G=8，更新 1 步 | 仅作硬件验收 | 13.79 GB |
| `eval-all` | 五臂、选解和适用的三项审计 | 7,624.95 秒 | 18.39 GB |
| `build-report` | 释放 CUDA 后在 CPU 统计与绘图 | 239.14 秒 | 不使用 GPU |

显存按十进制 GB 计。评测峰值为 18,385,731,584 字节。四个生成臂使用 vLLM，按 512 条分块，单次最多调度 128 个序列。标量臂使用 Transformers，批大小上限 64。五臂处理 100,360 条主评测输入和 5,195 条审计记录。计时含模型切换和审计，排除早先的候选生成、预判题和训练。不同长度与后端的吞吐不可直接互换。

**本机复核**　私有报告副本放在 `artifacts/eval06/run/build-report/`，Git 忽略整个运行目录。下面在仓库根目录校验报告清单、父回执及 10 个输出文件。完整数据、权重和逐题预测仍在原受控运行目录，复核全链需在该环境调用 `verigen_rl.utils.seal.verify(root, "build-report", "benchmark")`。

```sh
uv run python - <<'CHECK'
import hashlib, json
from pathlib import Path

root = Path("artifacts/eval06/run")
path = root / "build-report/manifest.json"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert sha(path) == "16dccbae9e292ed52d1dfae8aba4c68b13386f694faffef477162e8411a0431c"
m = json.loads(path.read_bytes())
assert (m["mode"], m["stage"], m["exit_status"]) == ("benchmark", "build-report", 0)
assert m["requires"]["eval-all"] == sha(root / "eval-all/manifest.json")
assert len(m["files"]) == 10 and all(sha(root / k) == v for k, v in m["files"].items())
print("Verified 10 benchmark outputs")
CHECK
```

读取 `statistics.json` 时，`arms` 表示每臂的结果，`paired.rlvr_bin` 比较二元臂与校准臂并对概率指标取共同合法样本。各选解方法的 `vs_orm` 字段统一对照 ORM 的最高分选解。数值用未舍入的数据计算，最后再取显示精度。见[结果表](../README.md#五臂实测结果)。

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

### 方案 A 的离线检查和执行顺序

[方案 A 模板](../configs/4090/providers.scheme_a.example.yaml) 让 DeepSeek Chat 和 Reasoner 各生成 5 条开发候选，由 DeepSeek Chat 仅对训练候选写批评。OpenAI mini 单独生成隔离评测池。项目执行非蒸馏规则，两条开发命令在联网前都会检查所有生成器和教师，拒绝 `openai.com` 及其任意子域。训练账本另查请求主机。别名、代理背后的真实上游和服务版本仍需操作者核实。模板的 `revision` 是公开模型别名，不能证明供应商冻结了权重。若有固定版本，在首个请求前记录并冻结。


在 Mac 工作树根目录用 Bash 执行。先将 `W` 指向私有缓存根目录，其中已包含七份 `sources`、本次审核过的 `excluded_families.json` 和隔离的 `holdout/{keys,process}.jsonl`。这套命令针对本次切分。首次准备运行目录或复核已有回执时执行第一段。不要在旧实现的目录上改写回执。

```bash
set -euo pipefail
umask 077
: "${W:?请先设置 Mac 私有缓存根目录}"
R="$W/run-scheme-a"
H="$W/holdout"
P=configs/4090/providers.scheme_a.example.yaml
py=.venv/bin/python
prep=("$py" scripts/run_4090_pipeline.py --run-dir "$R" --cache-dir "$W/sources" --exclude-families "$W/excluded_families.json" --providers "$P")
"${prep[@]}" prepare-data
"$py" scripts/run_4090_pipeline.py --check-providers --providers "$P"
```

`--check-providers` 仅读配置和环境变量，检查结构、预算、主机、模型身份隔离和密钥是否存在。输出只含验证结果、环境变量名和布尔值。缺任一凭据时非零退出。仅在已获相关数据发送及服务费用授权、已安全导出 `DEEPSEEK_API_KEY` 和 `OPENAI_API_KEY` 且检查通过后执行下段。不要打开 shell 调试回显。

```bash
"${prep[@]}" sample-pool
"${prep[@]}" distill-sft
"$py" scripts/prepare_holdout.py --run-dir "$R" --holdout "$H" --providers "$P" --sample --allow-remote-ood
"$py" scripts/prepare_holdout.py --run-dir "$R" --holdout "$H"
```

- `concurrency` 为 1–32 的整数，默认 4，模板为 12。每阶段共用一个连接池，凭据按请求单独设置，禁止重定向。HTTP 429、500、502、503、504 和传输异常最多再试 5 次，指数退避加随机抖动。遵守 `Retry-After` 秒数或 HTTP 日期，超过 120 秒则停止，待限流结束后用原命令继续。其他 HTTP 错误立即停止。已提交响应可重放，超时前后端可能已计费，重试可能产生额外费用。
- Reasoner 的 `max_new_tokens` 为 4,096，覆盖推理和最终回答。只读取最终 `content`，空文本会报错，绝不用推理过程补答案。`send_temperature: false` 时记录配置温度与未发送标志，不能把配置值解释为实际采样温度。其他模型默认发送温度。三阶段启动后固定 YAML，改变参数或实现须另开目录。
- 仅 `--sample --providers ... --allow-remote-ood` 可启用远端 HTTPS 评测采样，必须用 `key_env`，不支持内嵌密钥。只发送题面和固定格式要求，不发送判题键、测试、标签或 ProcessBench 记录。生成器 ID 和 API 模型名均与已封存的开发生成器及教师交叉检查。每题固定 16 个位置。远端采样的 `ood_config.json`、SQLite 配置及 `manifest.json` 均记录 `remote_ood: true` 和 `endpoint_host`。离线复核按原始响应逐条回放，不要求密钥。

## 3. 隔离测试输入

模型配置、训练数据、提示和干预规则冻结后再封存外部评测包，不让训练命令读取其中标签。三个 UTF-8 JSONL 的题号须精确匹配 `$R/data/test.jsonl`。每个 key 的来源与官方版本要另行留证。仓库不分发正式题解。完成 `prepare-data` 后即可在获准的机器上单独导出判题键，训练代码不导入导出器。只在私有 `$H` 取回评测字段，不调用推理服务。

```bash
umask 077
.venv/bin/python scripts/export_holdout_keys.py --run-dir "$R" --sources-dir "$W/sources" --holdout "$H"
```

`$R`、`$W/sources` 与 `$H` 归本人、权限 0700。导出目标须在仓库外，和运行目录、来源目录相互独立。有完整原始下载文件时可加 `--offline`。入口核对固定版本、文件摘要和题面投影。两份 HF 官方代码集把断言合并在 `test` 字段，按 [EvalPlus 官方发布包](https://github.com/evalplus/evalplus) HumanEvalPlus v0.1.10 与 MbppPlus v0.2.0 的基础输入逐项识别，保留 HF 全部断言。基础层和增强层分别在沙箱执行。数学答案自检，ProcessBench 保留步骤顺序及首错下标。缺项或参考程序失败时保留私有诊断，不发布判题键。成功后检查 `export.json`，含两份文件的摘要、覆盖和适配说明。已有成功文件不得覆写。

导出兼容性检查给每个参考程序 120 秒、512 MiB，组合列表特例为 1,536 MiB。另有多根、复数及官方增强输入为空的适配。后者采用 HF 的另一条独立官方断言。以下记录仅证明本地判题兼容性，不能作为模型分数或官方 EvalPlus 成绩。

### 统一判题资源和超时统计

**正式代码判题一律使用 30 秒和 2,048 MiB**，基础层与增强层共用一个截止时间。开发候选、五臂共享的隔离候选和每臂生成的修订解执行相同策略，不按题号或模型放宽。数学仍为 3 秒。2026-12-26 在 shared 的 Python 3.12.15 CPU 沙箱逐题串行测量，使用现有导出的判题键。计时覆盖两层子进程的创建、判题和回收。每题由独立进程读 Linux 的 `RUSAGE_CHILDREN.ru_maxrss`，取两层子进程中较大的峰值驻留内存（RSS），单位 KiB。

| 官方解 | 首轮墙钟秒数 | 峰值 RSS（KiB） |
| --- | ---: | ---: |
| HumanEval/15 | 4.105824335 | 86,984 |
| HumanEval/83 | 2.159484124 | 22,584 |
| HumanEval/139 | 7.049567892 | 22,588 |
| MBPP/255 | 3.044050126 | 1,126,156 |
| MBPP/392 | 3.165743053 | 58,496 |
| MBPP/599 | 16.334495289 | 22,584 |

同限额全量复测时 MBPP/599 用了 16.399958292 秒，MBPP/255 峰值 1,126,160 KiB。15 秒或 1 GiB 都不够。原始参考程序通过 541/542，唯一例外 HumanEval/160 的原文调用了禁用的 `eval()`。只对参考解核查语法树并替换为有界整数运算后通过 542/542。所有真实候选都必须自行安全实现运算，例如逐步解析并按优先级计算。调用 `eval()` 一律被安全策略拦截，计为基础层失败。不会改写模型输出或开放动态执行。私有测量记录在 `$H/shared-limits.json`，包含两轮结果和文件摘要，不随仓库发布。

- `eval-all/verdicts.jsonl` 保存原始判定，恢复时核对候选、判题键和限额的摘要。`pool_grading.json` 按全池、领域和数据集分别记录 `total_count`、`graded_count`、`timeout_count`。ProcessBench 独立零样本评测，不计入 16,672 条候选。报告重算并核对这些数字，展示判题覆盖率、首条覆盖及各臂每档 BoN 选中超时数。
- `TIMEOUT` 保留原序号，`label=null`、`hard=false`。不进入判别、校准、困难负例误放率或对应配对统计。若第 0 条超时，该题首条精确检验和三项干预均缺失，禁止挪用第 1 条。修订解超时也没有二元标签。判题设施故障仍会中止。
- 解题成功率保留全部题和全部 16 个位置。先用分数在 1、2、4、8、16 的嵌套前缀中选解，再查看判定。超时解可以被选中，选中后得 0。Pass@1 分母仍为 16，Top2 中任一条通过才记 1。各方法选中超时的条数见逐题曲线及 `statistics.json` 的 `timeout_selections`。

| 文件 | 格式与数量 |
| --- | --- |
| `$H/keys.jsonl` | 每题一行，共 1,042 行。MATH-500 提供 `problem_id,answer`。HumanEval+、MBPP+ 提供 `problem_id,base_tests,plus_tests`，两层都是可独立运行的 Python 断言字符串列表。MBPP+ 必须给 `entry_point`。须在可信参考解上复核兼容性。 |
| `$H/pool.jsonl` | 每题 16 条，共 16,672 行。遵循 [CandidateSolution](../src/verigen_rl/schemas/records.py)，slot 即 `sample_index` 从 0 到 15，ID 唯一，带真实版本、正的 token 用量与温度。禁止提供预判标签。 |
| `$H/process.jsonl` | 每个 ProcessBench 记录一条，共 3,400 行。仅 `problem_id,solution,first_error_step`。无错为 −1，有错给从 0 开始的首错位置。只做整链是否有错的零样本判断。 |

```bash
.venv/bin/python scripts/prepare_holdout.py --run-dir "$R" --holdout "$H"
```

上面是默认的离线核验。如果缺少候选池且**已另行授权**使用本机已运行的未见生成器，可在同一命令后加 `--sample --providers "$W/providers.yaml"`。默认只允许字面地址 `127.0.0.1` 和 `::1`。远端例外仅限前述方案 A 的显式授权流程。不要在共享卡上私自部署采样服务。入口会核实判题键和 OOD 身份，再生成或复核 `$H/manifest.json`。真实导出不一致必须停止。

## 4. 选择启动方式

### 已有完整 v3 权重时只做评测

这条路径不执行训练，也不调用优化器探测。它先核实 v3 当时通过的一步探测、数据来源、底座指纹和五份导出。上卡时另查实时空闲状态、物理 UUID、BF16 和运行库版本。训练入口仍然要求当天有效的完整预检。

1. 从已经封存的 v3 OOD 目录重建 MBPP+。下例中 `OLD` 和 `NEW` 必须是互不包含的私有目录，`R` 指向原训练数据和上游回执，`P` 指向同一套 OOD 配置。第一条命令只做校验和复制。已获授权且凭据已通过进程环境提供时，才运行第二条。

```bash
umask 077
args=(--run-dir "$R" --source "$OLD" --target "$NEW" --providers "$P")
uv run python scripts/repair_mbpp.py "${args[@]}"
uv run python scripts/repair_mbpp.py "${args[@]}" --allow-remote-ood
```

原账本和成功清单不改动。新提示只附加 MBPP+ 要求的函数名，评测与单轮修订使用同一份公开题面。新目录逐位置核对 378 × 16 个新请求及其他 10,624 个原响应。日志中断后已落盘的响应直接复用。没有收到响应的请求仍可能在提供方产生计费。语法错误、错函数名、超时都保留，禁止手动修改或按结果补采。

2. 在服务器建立独立目录 `D`。把原 `run` 下的 `data`、`run_manifest.json`、`prepare-data`、`sample-pool`、`distill-sft` 和完整 `arm0` 至 `arm4` 复制到 `$D/run`，把原 GPU 探测目录复制为 `$D/training-probe`。保留原有状态与部分预测在旧目录。将新候选包的 `keys.jsonl`、`process.jsonl`、`pool.jsonl`、`ledger.sqlite`、`ood_config.json`、`manifest.json` 和 `repair.json` 传入 `$D/holdout` 并比对文件摘要。源码必须有独立的 Git HEAD。只使用已经装好的 CPU 与 GPU 环境。

3. 先在隔离 CPU 环境里执行以下命令。将 `OLD_GRADES` 绑定为只读的旧 `eval-all/.progress/verdicts`，将 `$D/run/eval-all` 绑定为可写，其他输入均可只读挂载。若无可复用的判题，去掉 `--reuse-verdicts` 参数。修复前的 MBPP+ 判定永不复用。若已有修复后完整的冻结包，必须同时匹配父回执、修复证明、题池、账本和原判题文件摘要，并逐条核对输入、结果及顺序，才可直接沿用全部判定。

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/src" "$CPU_PY" scripts/eval_frozen.py \
  --run-dir "$D/run" --model-path "$M" --holdout "$D/holdout" \
  --prepare-only --workers 4 --reuse-verdicts "$OLD_GRADES"
```

4. 确认 `run/eval-all/frozen.json` 已生成。从服务器端新 Git 工作树提交一次性队列。变量 `DAY` 是获准使用的上海日期，格式为 YYYY-MM-DD，`GPU_PY` 是虚拟环境中的 Python 绝对路径。提前等待只用标准库，不申请显卡。队列和下方完整训练控制器互斥，只用一种。

```bash
umask 077
log=$(mktemp "$D/queue-$DAY.XXXXXX")
nohup "$GPU_PY" -ISBu scripts/queue_night.py --date "$DAY" -- \
  --eval-only --python "$GPU_PY" --run-dir "$D/run" --model-path "$M" \
  --holdout "$D/holdout" --batch-size 32 </dev/null >"$log" 2>&1 &
echo $! >"$log.pid"
```

只在指定日 00:00 当分钟查卡。没有空卡、时间错过、指纹不符或磁盘不足均停止。按长度分组，每批上限 32 条和约 28,000 个含生成预算的 token，显存不足自动缩批，单条仍失败时中止。分配器限额为 18.9 GB，保留 20 GB 峰值门槛。每条结果保存原位置、输入摘要、输出及用量，最终恢复原序。查看 `artifacts/shared-night/$DAY/eval-only.log` 中的实际批次进度。五臂合计 100,360 条主判别，另算干预。评测封存后释放 CUDA 上下文，再由 CPU 生成报告。若达到截止时间，仅保留可验证的部分进度，后续重启需另获授权。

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

示例预算假定清理后 MBPP 剩 237 题，另取 MATH 800 题、GSM8K 300 题。候选请求共 1,337 × 2 × 5 = 13,370 次，教师每条一次，最多 2,000 次。若批评通过率为 25%，预计约 500 条通过，仍要检查去重、长度与类别。Arm 4 的 200 组至少需要 100 条通过、70 条自然困难错解和 30 条简单错解。OOD 单独需要 16,672 次调用。

按模板计算，不含重试时开发候选的输出上限为 6,685 × (512 + 4,096) = 30,804,480 token，教师至多 1,024,000，OOD 至多 8,536,064。实际输入、输出和推理消耗取决于各端服务与题长。以服务方账单和本地用量账本核对，不能从请求数推断免费额度或总费用。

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
