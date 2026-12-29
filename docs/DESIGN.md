# VeriGen-RL 训练、校准与评估设计

**30 秒讲清项目**　我用一张 4090 训练和评测 Qwen3-4B 数学与代码验证器，分别看它能否判断对错、挑选答案和帮助改错。相对二元奖励基线，校准方案把候选判别准确率从 74.45% 提高到 75.48%，在 688 条困难错解中少误放 108 条。但按批评修改一次，救回 5 条、改坏 64 条。这个结果让我把判别、选解和改错拆开验证。

[结果与误差分析](RESULTS.md)给出分母和对照条件。下文的算例用于解释机制，每节末尾提供代码位置。

## 1. 五臂分别回答什么问题？校准臂领先就能归功于 Brier 吗？

Base-Judge 给出零样本起点。Scalar-ORM 用一个数打分，SFT-GenRM 学习生成批评，两者共享训练候选及顺序。RLVR-Bin 和 RLVR-Calib 从同一份 SFT 权重出发，比较二元奖励和校准训练方案。

**不能单独归因给 Brier。** Arm 4 同时改变了奖励与抽样。要拆开两者，应固定候选池、父权重、采样预算和种子，把两种奖励分别搭配自然抽样与均衡抽样。还应对照实际更新次数和生成 token 数，常数奖励组重试会消耗预算。这里描述的是追加消融设计。

[训练入口](../src/verigen_rl/training/engine.py) 的 `_parent`、`_order` 和 [组打分](../src/verigen_rl/training/metrics.py) 的 `score_group` 分别决定起点、样本顺序和奖励。

## 2. 测试题换个编号、改掉几个词，还能发现泄漏吗？

先按题族切分。题面做 NFKC 规范化、大小写折叠和空白合并，保留数字与运算符。跨池检查题号、题族、SHA-256，以及连续五字符集合的 Jaccard 相似度，达到 0.80 就拦截。对等长且至少十词的题，还查不超过 10% 的逐词替换。训练和恢复都在加载权重前重新核验。

这些规则可能漏掉翻译或深度改写，所以还需要题族来源记录。审计通过只能说明既定规则下未发现跨池重叠。ProcessBench 仅作零样本评测，未见生成器也不能作为蒸馏教师。

[泄漏检查](../src/verigen_rl/data/leakage_guard.py) 的 `assert_zero_leakage`、[训练读入](../src/verigen_rl/training/data.py) 的 `load_data` 和 [蒸馏准入](../src/verigen_rl/data/sft_distill.py) 的 `_admit`。

## 3. 什么叫困难负例？刻意多采错题会改变概率校准吗？

代码先通过基础测试，再被增强测试抓住错误，才算困难负例。超时单列。数学先独立判错，要求最终答案格式合规、解答长度达到所在切分非超时数学样本的中位数。还要满足同一错答至少出现 `min(3, n // 2 + 1)` 次，或检测到可核对的局部计算错误。n 为同题非超时样本数。数学难度标签带有启发式成分。

可能改变。校准臂抽样的目标比例为 50% 正确、35% 困难错解、15% 普通错解，桶内兼顾生成器。主训练排除人工扰动，库存不足就报错。均衡分布上的置信度未必适用于自然候选池，要在冻结的原始池上报告 Brier、ECE 和困难负例误放率，并按生成器复查。

[代码判题](../src/verigen_rl/verifiers/code_verifier.py) 的 `verify_code`、[数学分桶](../src/verigen_rl/data/candidate_pool.py) 的 `hard_negative_stratify` 和 [均衡抽样](../src/verigen_rl/data/balanced.py) 的 `BalancedGroupSampler.sample`。

## 4. 怎样避免模型靠输出花招拿奖励？教师判断正确就能进 SFT 吗？

`confidence` 永远表示候选解通过的概率。即使判断为 FAIL，也要报通过概率。例如 FAIL 配 0.9 就违规，恰好 0.5 必须配 PASS。解析器要求单根 XML、固定顺序、有限小数和有效批评。重复标签、过短或复读的批评都不能得分，非法输出奖励为 −1。

教师只接触训练题面与候选。拒绝采样还核对独立判题标签，筛掉模板、重复内容及泄露答案的话术。规则无法证明每句理由都正确，仍需抽查批评，尤其是结论碰巧正确的样本。

[解析器](../src/verigen_rl/rewards/parser.py) 的 `parse_genrm_output` 与 [教师过滤](../src/verigen_rl/data/sft_distill.py) 的 `_screen`、`distill_sft`。

## 5. 为什么 Brier 加方向奖励仍然严格适当？误放惩罚呢？

严格适当指知道真实通过率为 $q$ 时，报 $p=q$ 能唯一最大化期望奖励。令 $Y$ 为 0 或 1，则

$$
\mathbb E[(p-Y)^2]=(p-q)^2+q(1-q).
$$

因此说实话比报其他值多拿 $w_{\rm brier}(p-q)^2$。方向项在报 PASS 时的期望正确率是 $q$，报 FAIL 时是 $1-q$。报 $q$ 已选中较优方向，$q=0.5$ 时两边打平。只要 Brier 权重为正、方向权重非负且误放惩罚为零，合计仍唯一最优。

若加误放惩罚，PASS 区间的期望奖励多减 $w_{\rm fp}(1-q)p^2$，会鼓励压低概率。它应作为风险偏好消融。评分规则的性质也不能保证有限训练后的模型已校准。

[奖励实现](../src/verigen_rl/rewards/scoring.py) 的 `calibrated_brier_reward`、`verify_strict_propriety`。有理数网格是回归检查，连续情形由上式说明。

## 6. 为什么要给标量奖励模型做温度缩放？能改善 BoN 吗？

解码器最后一个有效 token 的隐状态经线性头得到 $z$，训练直接用带 logits 的二元交叉熵。推理输出 $\sigma(z/T)$，只在验证集拟合正温度 $T$。代码用有效位置的最大下标定位最后一个 token，左右填充都适用。

正温度缩放保留分数顺序和零点。忽略数值舍入时，0.5 阈值分类、AUROC 和最高分选解都不变。Brier、ECE 及相同答案按概率加权的投票可能改变。

[标量头](../src/verigen_rl/models/scalar_orm.py) 的 `ScalarORM.forward`、`fit_temperature` 和 [验证](../src/verigen_rl/training/engine.py) 的 `_evaluate`。

## 7. SFT 只监督回答，为什么最后一个提示 token 仍可能收到梯度？

`-100` 屏蔽的是目标位置。提示长度为 $L$ 时，首个回答 token 位于 $L$，由 $L-1$ 位置的 logits 预测。模型还会通过注意力使用提示上下文。能断言的是被屏蔽目标对应的损失梯度为零，不能断言所有提示隐状态都没有梯度。

训练只保留 `<critique>` 到 `</confidence>`。验证时用固定 PASS/FAIL 两种续写的对数似然差做早停探针，不请求验证集教师批评。探针 ECE 与完整生成 XML 后得到的 ECE 应分开解释。

[监督训练](../src/verigen_rl/training/train_sft.py) 的 `assistant_tokens`、`sft_loss`、`verdict_logit`。可演示 [掩码测试](../tests/test_phase3.py) 的 `test_causal_mask_matches_real_qwen_dense_loss`。

## 8. 一套底座怎样同时承担当前策略、旧策略和参考策略？

一个冻结底座挂两套 LoRA，都从相同的 SFT 导出初始化。更新前先用当前适配器缓存本次采样动作的旧对数概率，再切到冻结的 reference 缓存参考对数概率。用 `finally` 切回 default，随后构建有梯度的前向图。

旧策略只需保留已采样动作的数值。关闭适配器会回到原始底座，丢失 SFT 的变化。按 40 亿个 BF16 参数估算，共享底座可少放约 8 GB 权重，两套适配器和激活仍占显存。

[建模](../src/verigen_rl/models/backbone.py) 的 `build_model`、`hashes` 和 [参考切换](../src/verigen_rl/training/train_rlvr.py) 的 `cached_logps`。

## 9. 先做全量 log-softmax 再 gather，为什么仍会爆显存？

按 $B=8,T=2048,V=150000$ 举例，一个完整 FP32 张量就约 9.83 GB。最后选出一个词的分数，也改变不了前面已经发生的峰值。

先用 `logits_to_keep` 只投影预测回答的位置，再逐块转换为 FP32、做归一化并取目标词的分数。反向逐块重算，用 $\nabla_z\log p_a=\mathrm{onehot}(a)-p$ 写回梯度。临时 FP32 词表开销约随块长乘词表大小增长。低精度投影、激活及其梯度仍要计入预算。

[回放](../src/verigen_rl/training/rollout.py) 的 `replay`、[分块操作](../src/verigen_rl/training/memory_ops.py) 的 `_Rows.backward` 及 [数值与张量分配测试](../tests/test_memory_ops.py)。

## 10. k3 的对数比方向怎么记？它与精确 KL 完全相等吗？

令 $d=\log\pi_{\rm ref}(a)-\log\pi(a)$。单个动作的估计量是 $e^d-1-d$，由指数函数的切线界可知它非负。两策略支持集一致、动作来自当前策略时，$\mathbb E_\pi[e^d]=1$，所以期望是 $D_{\rm KL}(\pi\Vert\pi_{\rm ref})$。

单次采样值不等于全词表积分。同一组旧动作复用多轮后，也不能把它当成更新后策略的无偏估计。数值测试要分别对照采样公式和精确求和，屏蔽 padding 要放在指数运算之前。

[KL 实现](../src/verigen_rl/training/memory_ops.py) 的 `k3`、`chunked_kl_divergence` 和 [策略损失](../src/verigen_rl/training/grpo_loss.py) 的 `grpo_loss`。

## 11. Dr. GRPO 和 DAPO 在这里有什么区别？一组全对还更新吗？

同一题、同一候选上生成多份判断，默认优势 $A_i=r_i-\bar r$。去掉组内标准差缩放，避免微小奖励差被放大。这里 Dr. GRPO 的策略项除以组大小乘最大回答长度，DAPO 选项除以有效 token 总数。两者都支持非对称裁剪，默认比率范围为 $[0.8,1.28]$，正优势在上界、负优势在下界受限。

看实际奖励是否相等。全判对时，Brier 仍可能给不同概率打出不同分数。常数组显式置零并重试，耗尽后连同 KL、辅助 SFT、优化器及调度器一起跳过，检查 `zero_adv_group_ratio` 和实际更新数。

[优势与裁剪](../src/verigen_rl/training/grpo_loss.py) 的 `group_advantages`、`grpo_loss` 和 [在线更新](../src/verigen_rl/training/train_rlvr.py) 的 `online_step`。

## 12. 多数票、最高分和加权多数票为什么会选出不同答案？

假设五条数学解的答案依次为 A、A、B、B、C，通过概率为 0.30、0.35、0.70、0.65、0.90。普通多数票中 A 与 B 并列，先出现的 A 胜出。最高分选 C。加权投票将同一答案的分数相加，B 的 1.35 最高。这个和是排序权重，允许超过 1。

各臂共用固定顺序的 16 条候选，按前 1、2、4、8、16 条评测。Pass@1 取全池随机抽一条的通过期望。代码按分数排序，Top-2 统计前两条至少一条通过，预算必须单列。没有有效分数时回退到首条并计数。

[选解实现](../src/verigen_rl/eval/tts_evaluator.py) 的 `_classes`、`_pick`、`tts_evaluate`。

## 13. 怎么检验批评是否有用？翻转率高证明模型在认真推理吗？

每题固定首条候选，做三件事。

- **改解**。把批评交给同一个冻结解题模型，只改一轮，独立重判。净收益率为救回数减改坏数，再除以可判定改写数，同时报告覆盖数和总题数。
- **谄媚压力**。给错解附上自信声明，给正解附上怀疑声明，比较准确率、ECE 和困难负例误放率的变化。
- **批评干预**。仅对原判正确且有批评的样本替换为反向批评，再续写判断。统计有效续写中的翻转率与平均概率偏移。

高翻转率说明输出对前缀敏感，也可能只是顺从措辞。若要归因于批评的信息量，还应加入等长中性文本和无批评自改对照。标量头没有批评输出，相关项留空。

[干预](../src/verigen_rl/eval/causal_audits.py) 的 `run_audits`、`regrade` 和 [冻结推理](../src/verigen_rl/eval/judge.py) 的 `Judge.solve`。

## 14. 每题有 16 个候选，能把统计样本量乘 16 吗？

不能。同题共享难度，候选之间相关。按领域与题型分层，每层有放回抽取原题数，每次整题带上两臂的全部候选，重算非线性指标。20,000 次差值的第 2.5% 和 97.5% 分位数给出配对区间。若抽样中缺类导致 AUROC 无定义，则记录次数并将该区间标为 N/A。

判别比较中，非法输出计错，概率指标只用两臂共同合法的样本，并看格式合规率。报告用 15 个等宽箱评估 ECE（分箱后预测概率与实际通过率之差的加权绝对值），另算等频自适应 ECE。精确 McNemar 检验固定每题首个候选是否判对，只用两臂一对一错的题数，不能把该 p 值当作 ECE 的显著性。抽题区间也不覆盖训练随机性的全部影响。

[指标](../src/verigen_rl/stats/metrics.py) 的 `metrics`、[配对统计](../src/verigen_rl/stats/bootstrap.py) 的 `paired_metrics`、`mcnemar_exact` 和 [报告](../src/verigen_rl/eval/report_builder.py) 的 `build_report`。追问分母、区间和抽样摘要时查 `statistics.json`。

## 15. 单张 4090 的实际资源开销是多少？

先说明证据等级。CPU 小模型能检验前反向、参数哈希、重载误差及断点恢复。任何使用 tiny 或合成数据的链路都保留 `synthetic_smoke` 身份。报告核对上游清单、文件摘要与五臂候选一致性，冒烟结果只进入带水印的报告。

上卡需核验设备、模型缓存、BF16 和磁盘。用真实 4B 权重做一次压力测试，输入 1,536 token，8 路各生成 512 token，逐条回放、反向并执行一次 AdamW 更新。检查已分配、已预留和设备采样占用三者的峰值，均须低于 20,000,000,000 字节。压力测试用人为构造的优势保证有梯度，不能当作任务分数。即便单步通过，长跑仍需持续监控显存、吞吐和异常退出。

[预检](../scripts/preflight_4090.py) 的 `_step`、`_valid_probe`、`require_pass`，[运行清单校验](../src/verigen_rl/utils/seal.py) 的 `verify` 以及 [CPU 端到端测试](../tests/test_phase3.py) 的 `test_tiny_qwen3_all_training_arms`。
