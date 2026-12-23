# Data Mixing · 固定训练预算下的数据配比

[**研究报告**](report/README.md)　·　[重复间隔与倍率](report/spacing.md)　·　[结果表与字段](report/data/README.md)　·　[数据准备](DATA.md)　·　[实验手册](EXPERIMENTS.md)

这个目录研究两个问题。给定相同的训练 token 数，怎样分配八个主题的份额？如果只想提高某一领域的文本预测能力，应该在什么时候加入哪些数据？

## 先按训练目标选方案

| 训练目标 | 当前建议 | 最重要的证据 |
|---|---|---|
| 通用预训练 | 保留原配比 `m1` | 全程 `choice9` 让 R2 的 12 项均分提高 0.42 个百分点，但全量损失增加 0.0653，三个新任务均分下降 0.45 个百分点。[整体配比](report/README.md#mixtures) |
| 提高已选任务的准确率，同时控制全量损失 | 优先复验最后 20% 切换到 `bench` | 相对分阶段基线，R2 的 12 项均分提高 0.34 个百分点，新三项提高 0.28，全量损失增加 0.0205。[迁移评测](report/README.md#transfer) |
| 提高特定领域的文本预测能力 | 在衰减期加入未见同域文档 | 代码、问答、商业和研究类的两倍实验中，新文档的目标损失均最低。[时机与数据来源](report/README.md#timing) |
| 只有已有文档，想把目标份额翻倍 | 在本次 5,500 步衰减期内，让同一片段的两次出现相隔约半个阶段 | 4 个领域、6 组配对中，长间隔重复的目标和全量损失都低于加权与原重复。研究类相对原配比仍有全量代价。[跨领域复验](report/README.md#domains) |

整体配比实验使用按聚类分开的数据池。单域实验从同一个长程模型分叉，使用 v1 合并数据流。两个系列的 R2 规模相同，训练预算不同，不能直接比较绝对分数。

## 查结果

- **整体配比**　[每组均值](report/2026-12-14/data/summary.csv) · [各模型分数](report/2026-12-14/data/per_run.csv) · [全程迁移](report/2026-12-14/data/transfer.csv) · [分阶段迁移](report/data/phase_transfer.tsv)
- **单域续训**　[全部终点](report/data/endpoints.csv) · [同组差值](report/data/comparisons.csv) · [验证轨迹](report/data/validation.csv) · [逐任务分数](report/data/tasks.csv)
- **实验进度**　[采集范围与缺失项](report/data/README.md#coverage)。研究类 3× 的加权、原重复和新文档已有终点。新排程 `C-rep-sixth` 的中途读数[单独保存](report/data/interim.csv)。

## 复现实验

从 Megatron-LM 根目录执行命令。已有结果可直接在仓库内查阅。

新实验见 [ClimbMix v2.1 · 200B RegMix](REGMIX_V21.md)。可用 `STAGES=A,B bash data_mixing/regmix_v21.sh plan` 在本地查看 64 次实验的配额和预计重复量。

| 环节 | 数据和程序 | 操作说明 |
|---|---|---|
| 生成训练数据 | [主题映射](configs/climbmix_groups_v1.json)、[原始权重](configs/climbmix_v1_m1_reference.json)、[聚类池](pool_polaris.sh)、[固定配比](mix_text.py) | [建池](DATA.md#pool) · [固定配比与分词](DATA.md#fixed) · [v1 验证集](DATA.md#v1) |
| 筛选整体配比 | [RegMix](regmix.py)、[目标函数](objective.py)、[训练清单](configs/sweeps)、[训练入口](mix_sweep.sh) | [筛选和跨规模验证](EXPERIMENTS.md#regmix) |
| 切换配比 | [分阶段采样](phase_dataset.py)、[迁移评测](phase_transfer.py) | [分阶段迁移](EXPERIMENTS.md#transfer) |
| 比较干预时机 | [短期预实验](pilot_submit.py)、[长程续训](r2_tpp50.py) | [A–E 对照](EXPERIMENTS.md#pilot) · [TPP50](EXPERIMENTS.md#duration) |
| 比较加权、重复和新文档 | [冻结计划](anneal_plan.py)、[衰减期训练](r2_anneal.py)、[排程与核验](repeat_spacing.py) | [单域实验](EXPERIMENTS.md#anneal) · [重复间隔](EXPERIMENTS.md#spacing) · [本地测试](DATA.md#tests) |
| 同时提高代码、问答、商业的份额 | [联合排程](joint_plan.py)、[提交入口](r2_joint.sh) | [三域联合配比与单域对照](EXPERIMENTS.md#joint) |

<a id="intermediate-repeat-gaps-on-both-c06-orders"></a>

### 预览作业

以下命令只显示执行计划。提交训练、检查已有对照和重新汇总评测的方法见[实验手册](EXPERIMENTS.md)。

```bash
python -m data_mixing.phase_transfer --dry-run
python -m data_mixing.r2_tpp50 --dry-run
python -m data_mixing.r2_anneal --experiment c06sweep --dry-run
bash data_mixing/r2_joint.sh --dry-run
```

两种顺序的间隔档位见[排程说明](EXPERIMENTS.md#intermediate-repeat-gaps-on-both-c06-orders)。按日期整理的旧报告保留在[历史索引](report/data/README.md#archive)。
