# Data Mixing 结果索引

[主报告](../README.md) · [间隔与倍率](../spacing.md) · [实验手册](../../EXPERIMENTS.md) · [历史记录](#archive)

<a id="coverage"></a>

## 覆盖范围与缺失项

**Polaris 快照，2026-12-16 15:56（北京时间）。** 原始训练目录为 `~/ckpts/mix` 和 `~/ckpts/runs`。日期目录保存当时的快照，旧的 `pending.csv` 只记录当时的队列。下表各行有重叠，不能把它们相加当作独立训练次数。

| 范围 | 已收集 | 例外 |
|---|---|---|
| 整体配比筛选和验证 | 309 个计划，307 个完成。其中 65M 完成 215 个，R1 分层池 38 个，R1 主验证 33 个，R2 主验证 21 个 | 早期分层池 `rm009`、`rm010` 中断。192 个随机配比中只有 128 个有可比的九项评分 |
| 整体配比主验证 | 18 组各 3 个种子，共 54 个模型，均有 12 项评测 | 折中组 `mid`、`compromise` 无完全匹配的训练池及采样方式 |
| R2 新任务迁移 | 全程 6 个模型，分阶段 9 个模型，均有 3 项零样本结果 | 全程只测 `m1`、`choice9`。分阶段只测 `ph_m1`、`ph_bench`、`ph_choice9` |
| 单域短期预实验 | R1 和 R2 各 A、B、C、D、E 五组 | 38 篇代码文档的小验证集。两规模都有计算机科学选择题，R2 另有 12 项 |
| 单域长程与衰减期 | 54 个终点，共 650 个模型与步数的组合。包括长程 A、短窗口、长窗口及 51 个衰减期分支 | 代码 3× 新文档组缺第 25,000 步验证，终点完整 |
| 单域长程下游 | 47 个终点有 12 项评测，其中 44 个还有筛选题评分。另有 3 个长程模型的代码生成结果 | 代码原顺序的 7 个衰减期分支无 12 项数据。第二种顺序有配对结果。代码无其他 19 类逐类损失 |
| 最近一批单域复验 | 9 个新训练中 8 个完成，8 份报告和 7 份计划内评测已完成。`c11long` 只计划验证损失 | `c06dose3` 训练 9838 运行中，报告 9839、评测 9840 依赖训练成功 |

**研究类 3× 有两批结果。** `c06_1_3x_B`、`c06_1_3x_C-rep`、`c06_1_3x_C-fresh` 的终点均已在表内。`c06_1_3x_C-rep-sixth` 的冻结排程已知，截至第 23,500 步的三个完整验证点只放在 [interim.csv](interim.csv)。它未参与终点、配对和均值计算。任务状态见 [jobs.csv](jobs.csv)，运行中作业的退出码不能用来判断最终成功。

## 从问题找到表

### 整体配比

整体配比的训练及 12 项下游结果沿用 12 月 14 日归档。分阶段新三项来自 `~/ckpts/mix/benchmark_r2_phase_transfer/paired.tsv`，由作业 9671、9672 恢复并评测。两批迁移结果已核对每个模型的 `results.json`，MMLU、RACE、TruthfulQA MC2 分别有 14,042、1,045、817 道题。

| 需要复核的内容 | 数据 | 读取方法 |
|---|---|---|
| 模型、份额、训练池、种子及分叉 | [inventory.csv](../2026-12-14/data/inventory.csv) | `groups_*` 表示起始权重，`decay_groups_*` 表示衰减期权重，`fork` 为父模型 |
| 每个配比的得分与控制组 | [summary.csv](../2026-12-14/data/summary.csv) · [per_run.csv](../2026-12-14/data/per_run.csv) · [deltas.csv](../2026-12-14/data/deltas.csv) | 各任务准确率和 `acc12` 为百分数，差值为百分点。损失保持原单位 |
| 12 项如何拆分 | [task_groups.csv](../2026-12-14/data/task_groups.csv) | `same_tasks9` 是参与筛选的九项，`extra3` 是原评测独有的三项。`no_copa` 为事后敏感性检查 |
| R2 换任务后能否迁移 | [全程 transfer.csv](../2026-12-14/data/transfer.csv) · [分阶段 phase_transfer.tsv](phase_transfer.tsv) | 前者模型原分为百分数，后者为 0–1 比例。两者差值都是百分点。`mean3` 先按任务等权，`seed=mean` 再按种子等权 |
| 小模型筛选、R1 分层池与折中配比 | [sweeps.csv](../2026-12-14/data/sweeps.csv) · [r1pool.csv](../2026-12-14/data/r1pool.csv) · [controls.csv](../2026-12-14/data/controls.csv) | 前两表的准确率按 0–1 比例。折中表每个方案有两行，比较时看 `control` |

筛选九项包括 ARC-Easy、ARC-Challenge、OpenBookQA、SciQ、HellaSwag、PIQA、WinoGrande、COPA、Social IQA。前四项组成报告中的科学四项。正式 12 项另外包含 BoolQ、LAMBADA-OpenAI 和 CommonsenseQA。六项使用 `acc_norm`，其余使用 `acc`，具体以 [tasks.csv](tasks.csv) 的 `metric` 列为准。各任务等权，不按题量加权。

### 单域长程续训

先按 [endpoints.csv](endpoints.csv) 的 `run` 选模型，再用同一键查询轨迹、任务和来源。示例 `c06_2_2x_C-rep-half` 表示研究类、数据顺序 2、两倍、半阶段重复。`domain` 表示干预对象，代码和问答只覆盖聚类中按格式筛出的文档。`A` 和 `A2` 为未干预基线。**空字段表示未测或不适用，零表示实测差值在表中精度下为零。**

| 文件 | 行的含义 | 关键字段 |
|---|---|---|
| [runs.csv](runs.csv) | 一个实际训练终点 | `cohort` 是 `~/ckpts/runs/` 下的原始目录，`plan_id` 是完整冻结计划哈希。`small12` 和 `bench` 指示是否有对应评测 |
| [endpoints.csv](endpoints.csv) | 一个终点的原分与默认对照差 | `control` 指向基线。`delta_*` 均为本行减基线。`delta_other19` 排除目标所在整个聚类后等权平均，`worse_other19` 统计其中损失上升的数量 |
| [comparisons.csv](comparisons.csv) | 一组有方向的模型对照 | `run − reference`。`paired_points` 仅统计第 22,000 步之后共有的验证点，`lower_both` 指目标和全量损失同时严格较低的点数 |
| [validation.csv](validation.csv) | 一个模型在一个验证步的原始损失 | `target_large` 为主指标，`target` 为小验证集，`all` 为全量，`group_mean` 为八主题均值，另列各主题及可用聚类 |
| [tasks.csv](tasks.csv) | 一个终点的一项任务或 12 项均值 | `score_pct` 是百分数，`delta_pp` 对照同一模型在 `endpoints.csv` 中的 `control`。`macro_average_12` 每模型共 29,893 题 |
| [bench.csv](bench.csv) | 一个模型在筛选题上的 36 项读数 | 九项汇总和 11 个任务各自的 bpb、choice NLL、准确率。`acc9` 及各准确率为 0–1 比例 |
| [timing_eval.csv](timing_eval.csv) | 长程 A、C-short、C-long 在 22,000 和 27,500 步的评测 | 12 项及其均值、HumanEval、MBPP。`score_pct` 为百分数，相对同一步 A 的变化为百分点 |
| [spacing.csv](spacing.csv) | 每种重复排程一行，含运行中的 3× | `labels` 为相邻间隔总数，`same_step` 为零间隔数。`seen_步数` 为截至该步读过的不同原始标签位置数，覆盖率除以 `seen_27500`。`order_sha256` 标识实际顺序 |
| [pairs.csv](pairs.csv) | 最近一批有评测的 7 个新模型，逐个对照及跨顺序平均 | 对齐每道题的正确性，含逐任务计数、百分点差和题目标准误。`c06late_mean` 是两种顺序的配对平均 |
| [jobs.csv](jobs.csv) · [interim.csv](interim.csv) | 最近一批 26 个 Slurm 作业和单列的在训轨迹 | 时间为北京时间，`gpus` 是已分配的总卡数。中途损失取自 `pilot.log`，不补齐尚未观测的步骤 |

**对照复用。** 原始 A 的稳定期前段来自共享前缀。C-short、C-long 和代码 3× 的默认对照为 A。其余衰减期干预对同领域、同顺序的 A2。研究类原顺序各档共用一个 A2。反复出现在多份报告中的对照只计一次。代码原顺序的早期汇总只有四个损失指标，各主题明细由 `c11long` 对同一批日志的重新汇总补齐。

**数值精度。** 损失使用 Polaris 的六位小数再做差。相比早期先做差再取整的表，个别八主题均值变化相差 0.000001。`bench9`、`choice9` 越低越好，准确率越高越好。`acc9` 为筛选题表现，不能与正式 12 项均分混用。

### 如何复核逐题误差

按任务、`doc_id` 和 `doc_hash` 对齐同一题。`diff_neg2` 至 `diff_pos2` 记录各顺序正确性差之和等于 −2 到 +2 的题数。除以 `orders` 即为逐题平均差。单顺序只可能取 −1、0、+1。`macro_average_12` 行仅汇总均分及标准误。

每个任务内求逐题平均差的样本方差，除以该任务题数。将 12 项的值相加后开方，再乘 `100 / 12`，得到百分点标准误。该估计只刻画固定模型和任务下换题的波动，没有校正多重比较，也不包含训练种子或任务选择的不确定性。

| 复验 | 新模型 | 主要比较 |
|---|---|---|
| P0 固定首次出现 | `c06late`、`c06late2` | 同顺序 `C-rep-half` |
| P1 跨领域 | `c11long`、`c11long2`、`c01long`、`c05long` | 同顺序 B 和 `C-rep`。代码第一顺序没有逐题数据 |
| P2 跨倍率 | `c06dose15`、`c06dose2`、`c06dose3` | 同倍率 B 和共用 A2。3× 尚无终点 |

原有逐题统计见[研究类间隔扫描](../2026-12-16/data/pairs.csv)和[跨领域对照](../2026-12-15/data/domain_tasks.csv)。新批次代码版本为 `7e12db5e4`，训练、验证、筛选题与正式任务分别查 `pilot.log`、`anneal.tsv`、`bench.tsv`、`benchmark_small/scores.tsv`。冻结计划、对照目录、顺序与覆盖记录见各组 `cohort.json`。未在仓库中复制模型权重和逐题原始文本。

<a id="archive"></a>

## 历史记录

下面是实验进行时的快照。旧文中“重复”通常指原始顺序 `C-rep`，当时的排队状态和后续建议只对应当次采集时间。

- [12 月 11 日研究笔记与论文规划](../2026-12-11.md) · [12 月 13 日报告](../2026-12-13/README.md) · [图表版](../2026-12-13/report.html)
- [12 月 14 日主验证、方法和附录](../2026-12-14/README.md) · [图表版](../2026-12-14/report.html) · [短期预实验](../2026-12-14/data/pilot.csv) · [早期补充评测](../2026-12-14/data/extra_eval.csv)
- [12 月 15 日四档倍率](../2026-12-15/README.md) · [四领域对照](../2026-12-15/cross_domain.md) · [原始份额](../2026-12-15/data/domain_results.csv) · [各档配对](../2026-12-15/data/c06_paired.tsv)
- [12 月 16 日双顺序间隔扫描](../2026-12-16/README.md) · [累计块集合](../2026-12-16/data/matched_blocks.csv) · [双顺序平均](../2026-12-16/data/endpoints.csv)
