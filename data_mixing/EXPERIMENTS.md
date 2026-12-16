# Data Mixing 实验手册

[项目首页](README.md) · [研究报告](report/README.md) · [结果表与字段](report/data/README.md) · [数据准备](DATA.md)

在 Megatron-LM 根目录运行。本页保留训练与收集命令，实验结果统一见[主报告](report/README.md)。先确认使用的训练池、起点和对照组。

| 需要做的事 | 入口 | 输入和对照 |
|---|---|---|
| 找整体配比、比较全程和分阶段训练 | [RegMix](#regmix) · [分阶段迁移](#transfer) | 按聚类建池，用同种子的 `m1` 或 `ph_m1` |
| 检查采样、加权和顺序的短期影响 | [短窗口 A–E](#pilot) | v1 50B 合并流，单独的 R1 / R2 稳定期 |
| 测试代码加量能保留多久 | [TPP50](#duration) | 稳定期分叉，恢复自然采样后对照 A |
| 在衰减期改变单一领域 | [单域续训](#anneal) · [两种顺序](#order) | 从第 22,000 步分叉，与同顺序 A2 配对 |
| 固定增量，调整重复间隔 | [间隔扫描](#spacing) · [固定首次出现、跨领域与跨倍率](#extensions) | 复用冻结计划与已有对照 |
| 同时提高代码、问答、商业的份额 | [三域联合配比](#joint) | 同顺序重跑 A2，逐域对照单域 2× 的效果 |

## 预览与提交

下面的预览不提交作业。带 `--check-spacing` 的检查还需要 Polaris 上对应的冻结计划。后文的 `sbatch`、`--submit` 和省略预览参数的训练命令会实际占用资源。

```bash
python -m data_mixing.phase_transfer --dry-run
python -m data_mixing.r2_tpp50 --dry-run
python -m data_mixing.r2_anneal --experiment c06late --dry-run
```

<a id="regmix"></a>

## 整体配比与目标函数

使用 [ClimbMix 聚类池](DATA.md#pool)。`bench9`、`choice9`、`acc9` 只统计九项非标签任务，和早期的 11 项 `choice` 区分。正式 12 项评测另外取题。已跑配置见[训练清单](report/2026-12-14/data/inventory.csv)，其中部分历史 JSONL 只在集群上使用过，本地配置见 [configs/sweeps](configs/sweeps)。

### 训练池和清单

在 Polaris 激活 Megatron 环境，设定 `POOL` 为当前实验的本地池目录。`mix_sweep.sh` 默认读取 `$POOL/valid_sets_fast.tsv` 和 `BENCH_ITEMS`。每个 JSONL 条目指定唯一的 `name`、主题权重 `groups`、学习率 `lr` 和 `seed`。同名已完成作业会被复用，改变设置时要换名字。

| 规模 | `CONFIG` | 单次 GPU | 训练步数 | 训练 token | 实验用池 |
|---|---|---:|---:|---:|---|
| 65M | `llama3_mix` | 1 | 4,000 | 1.05B | `climbmix_pool_6e8` |
| R1 | `llama3_mix_r1` | 4 | 7,000 | 7.34B | 常规全程 `2e9`，折中和分阶段 `3e9` |
| R2 | `llama3_mix_r2` | 8 | 11,000 | 11.53B | `3e9`，学习率 2.1e−3 |

池名后缀表示每个聚类的预算。按 [pool_weights.py](pool_weights.py) 检查各聚类遍数。例如 R2 的 `bench` 约需 c06 的 2.37B 和 c12 的 2.30B token，使用 2e9 池会重复部分样本。

```bash
# 准备离线筛选题，在已有题库时可跳过
VLLM_PYTHON=/fast/users/zhuangxinlin/envs/vllm/bin/python bash data_mixing/bench_items.sh
# 从已准备好的 65M 训练池预览作业
S=data_mixing/configs/sweeps
POOL="$POOL" DRY_RUN=1 bash data_mixing/mix_sweep.sh "$S/m1_lr.jsonl"
```

去掉 `DRY_RUN=1` 会实际提交。独立训练默认每个模型一个 idle 作业，`JOBS=8` 可将多次训练分给八个作业。被抢占后从检查点恢复。终点权重导出到 `$OUT_ROOT/runs/mix_<name>/hf/main_iter<N>`，评分写 `bench.json`。正常流程在导出和评分后清理 Megatron 检查点，分阶段父模型会保留分叉所需的检查点。

### 筛选题与正式评测

[bench_items.sh](bench_items.sh) 从训练分区每项最多抽 1,000 道题，共 10,400 条。LAMBADA 没有训练分区。BoolQ 和 CommonsenseQA 的答案是标签，其每字节比特数受标签先验影响，九项指标排除这两项。早期 `choice` 和 `bench_all` 覆盖 11 项。

- [bench_bpb.py](bench_bpb.py) 按 ladder 的零样本约定评估每个选项，前缀使用 EOS，不添加 BOS。`bench9` 汇总正确答案的 bits/byte。`choice9` 对每个选项按字节归一化对数似然，再对所有选项归一化，取正确选项份额的负对数。`acc9` 是九项平均准确率。
- `python data_mixing/objective.py --pool "$POOL" logs/mix_*.out --json results.json` 从训练日志及匹配版本的评测文件收集结果。`mix_compare.py` 默认用 Welch 标准误，`--paired` 只比较共有种子。
- `bench_rescore.sh` 可对已导出的权重重算。先用 `DRY_RUN=1` 查看范围。下面的全训练分区复核使用独立的 `bench_all.json`，保留原评分。先等重评作业完成，再执行后两条。

```bash
PER_TASK=0 VLLM_PYTHON=/fast/users/zhuangxinlin/envs/vllm/bin/python bash data_mixing/bench_items.sh
#   -> /fast/users/zhuangxinlin/data/bench_items/small_train_all.jsonl (~16x the 10,400 items of n1000)
BENCH_ITEMS=/fast/users/zhuangxinlin/data/bench_items/small_train_all.jsonl BENCH_NAME=bench_all.json \
    bash data_mixing/bench_rescore.sh /fast/users/zhuangxinlin/ckpts/mix/runs/mix_r1_*_s*
python data_mixing/objective.py --pool $POOL logs/mix_r1_*_s*.out --bench bench_all.json --json r1_all.json
python data_mixing/mix_compare.py r1_all.json --base r1_m1
```

15 个 R1 模型把筛选题从 10,400 条扩至 169,400 条后，`bench9` 和 `choice9` 的平均绝对变化分别为 0.00092 和 0.00026。正式评测仍使用独立题目，见[指标字典](report/data/README.md)。

### 回归拟合与折中候选

[regmix.py](regmix.py) 支持继续采样（`--start K`）、拟合（`fit`）、筛选 Pareto 前沿（`front`）、选择跨规模复验配比（`pick`）和插值（`blend`）。历史 65M 输入由 `logs/archive/regmix_results.json`、各模型 `objective.read_bench` 和优选、基线日志合成。下例中的 `R` 指向当时使用的 JSON，换机器后要改成对应的本地路径。

```bash
S=data_mixing/configs/sweeps
R=/fast/users/zhuangxinlin/tmp/regmix5/small.json
python data_mixing/regmix.py fit   --list $S/regmix.jsonl --list $S/regmix2.jsonl --results $R --target all
python data_mixing/regmix.py front --list $S/regmix.jsonl --list $S/regmix2.jsonl --results $R --x group --y bench --also all,cluster,choice9
python data_mixing/regmix.py front --list $S/regmix.jsonl --list $S/regmix2.jsonl --results $R --x all --y bench --also group,choice9
```

`front` 在已训练配比的范围内，找出预测横轴指标不劣于 `m1` 且纵轴损失最低的候选。65M 留一预测 RMSE 为 `group` 0.0062、`all` 0.0060、`bench` 0.0109。只优化 `all` 的候选预测改善 0.019，代价为 `bench` 上升 0.005。保持 `group` 或 `all` 不变时，预测的 `bench` 改善分别约 0.009 和 0.011，接近拟合误差。

[r1_compromise.jsonl](configs/sweeps/r1_compromise.jsonl) 包含原配比与 `bench` 的中点 `mid` 和约束候选 `compromise`，各三个种子。待训练及评分完成后，将 `R1_RESULTS` 指向 `objective.py --json` 生成的候选与基线结果。

```bash
CONFIG=llama3_mix_r1 GPUS=4 POOL=/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_3e9 \
    bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/r1_compromise.jsonl
python data_mixing/mix_compare.py "$R1_RESULTS" --base r1_m1
```

### 从 65M 到 R1 的排序迁移

R1 分层池 `climbmix_pool_r1_strat4b_s20261206` 有 38 个完成模型，与验证组一起提供 41 个共同配比。早期 64 个随机实验未保留权重，可比较下游评分的共同配比有 25 个。分层池的原始分片存放于 [Polaris CDE 归档](../ladder/EVAL.md#polaris-archive)，训练时按需恢复约 252.4 GiB 至 `~/archive_cache/20261213-CDE/`。原池保留验证集和元数据。

沿用上节的 `S`、`R` 并设置 `POOL`。`regmix.py transfer` 按相同主题权重对齐配比。`pick --pool ... --tokens ...` 可排除需要超过一遍的候选。

```bash
python data_mixing/objective.py --pool $POOL logs/mix_r1pool_v1_*.out logs/mix_r1_*_s*.out --json large.json
python data_mixing/regmix.py transfer --small-list $S/regmix.jsonl --small-list $S/regmix2.jsonl --small-list $S/verify1.jsonl \
    --small-list $S/m1_seeds.jsonl --small-list $S/m1_seeds_bench.jsonl --small $R \
    --large-list $S/r1_fullpool_v1_fit.jsonl --large-list $S/r1_fullpool_v1_holdout.jsonl --large-list $S/verify_r1.jsonl \
    --large-list $S/verify_r1b.jsonl --large large.json
```

### 只在衰减期切换配比

在清单中指定 `decay_groups` 后，[pretrain_phase.py](pretrain_phase.py) 使用 [PhaseDataset](phase_dataset.py) 逐样本选择分片。每个分片从前段读到的位置继续，保留已消费的样本进度。为保证父模型和分支在切换前的顺序一致，`pool_weights.py` 会拒绝任一分片达到 0.99 遍的计划。

`fork` 指向同计划、同种子的父模型，在切换点恢复优化器与学习率进度。一个作业先训练父模型，再依次训练其分支。R1 的 [r1_phase.jsonl](configs/sweeps/r1_phase.jsonl) 在第 5,600 步分叉，`bench` 和 `group` 各续训 1,400 步。历史 R1 `ph_choice9` 单独重跑了相同前段计划。待结果收集后，用 `PHASE_RESULTS` 指向同种子对照和各分支的 JSON。

```bash
CONFIG=llama3_mix_r1 GPUS=4 POOL=/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_pool_3e9 \
    bash data_mixing/mix_sweep.sh data_mixing/configs/sweeps/r1_phase.jsonl      # 3 jobs: one per seed, ~5 h each
python data_mixing/mix_compare.py "$PHASE_RESULTS" --base r1_ph_m1 --paired
```

<a id="transfer"></a>

### R2 分阶段模型的迁移评测

R2 的 `ph_bench` 与 `ph_choice9` 从同种子 `ph_m1` 第 8,800 步续训至 11,000 步。[phase_transfer.py](phase_transfer.py) 对三组各三个种子进行评测。

| 命令参数 | 行为 |
|---|---|
| `python -m data_mixing.phase_transfer --dry-run` | 仅预览恢复与评测作业 |
| `python -m data_mixing.phase_transfer --submit` | 提交 CPU 恢复和其后的一卡评测，复用完整结果 |
| `python -m data_mixing.phase_transfer --collect` | 从已有的九份结果重新写出 `paired.tsv`，无需 GPU |

恢复程序校验归档索引与文件，只恢复九个 `main_iter11000` 到 `~/archive_cache/20261214-ABCD`。推理种子为 1234，零样本，自动选择 token 约定。收集器检查模型路径、MMLU 的 57 个学科、RACE 和 TruthfulQA MC2 的实际样本数。输出目录为 `~/ckpts/mix/benchmark_r2_phase_transfer`。[本地配对表](report/data/phase_transfer.tsv)的原分是比例，差值为百分点。

<a id="pilot"></a>

## 单域短期预实验

原始文本默认位于 `s3://bucket1/public/datasets/climbmix_v1/m1`，由 `ladder/data/m1.sh` 加载个人配置。`PILOT_RAW_ROOT` 可指定其他 S3 前缀或本地目录。Llama 3 使用 `/fast/public/datasets/megatron_data/llama3/climbmix_v1_m1`。计划按 tokenizer manifest 将每个分词片段映射回相同的 Parquet 行组。输出和采样缓存写入个人空间。

| 分支 | 与原始流的差别 |
|---|---|
| A | 原始采样顺序 |
| E | 每 32 步内摊匀目标标签量，分别保留含目标块和背景块的相对顺序 |
| B | 使用 A 的顺序，分别调整目标和背景 token 的损失权重 |
| C | 用未见目标文档替换部分纯背景块，窗口边界的累计配额取整到完整块。含目标块内的背景文本保留 |
| D | 采用 E 的排列和 B 的权重，按块原位置查标签 |

R1 从第 5,600 步分叉，学习率 2.8e−3，1 节点 8 卡，复用 35,000 步的父采样计划。R2 从第 8,800 步分叉，学习率 2e−3，2 节点各 4 卡，使用 55,000 步父计划。两者均为种子 1234、全局批量 256、序列长度 4,096。稳定期干预 960 步后共同读 160 步无目标数据，每 160 步评估一次未加权损失。主读数为 R1 第 6,560 步和 R2 第 9,760 步，另保留 6,720、9,920 步的末尾读数。

### 准备、检查与提交

每个新配置指定独立 `PILOT_PLAN`。默认 `c11-code` 选含可识别语言的围栏代码或 Python 函数定义的文档。`PILOT_TARGET=c01-qa` 选问答格式，`c05-business` 取整个商业聚类。R2 准备时在脚本后附 `--start 8800 --train-iters 55000 --cache-hash HASH`，使用对应父模型的真实缓存哈希。提交时加 `--config llama3_r2 --gpus 4`。

下面分阶段执行，先等待准备完成再检查文件，提交后等训练结束再生成报告。`--smoke-steps` 会实际使用 GPU。

```bash
mkdir -p logs
export PILOT_PLAN=/fast/users/$USER/ckpts/pilot_plans/r1_c11_code_v1
sbatch data_mixing/pilot_prepare.sbatch
# After preparation, inspect effective exposure and the size of the held-out target.
cat "$PILOT_PLAN/plan.json"
head "$PILOT_PLAN/exposure.tsv"
python -m pytest -q -o addopts= -p no:cacheprovider data_mixing/tests/test_pilot.py
python -m data_mixing.pilot_submit all --plan "$PILOT_PLAN" --dry-run
# Optional short GPU integration check for all arms, with separate checkpoints.
# python -m data_mixing.pilot_submit all --plan "$PILOT_PLAN" --smoke-steps 2
# Production submissions. The second command reuses the queued or completed A.
python -m data_mixing.pilot_submit ae --plan "$PILOT_PLAN"
python -m data_mixing.pilot_submit abc --plan "$PILOT_PLAN"
# Or submit all five arms, B/C/D depending on A/E.
# python -m data_mixing.pilot_submit all --plan "$PILOT_PLAN"
# Set RUN_PREFIX to the absolute run prefix printed at submission.
python data_mixing/pilot_report.py "$RUN_PREFIX"
```

`exposure.tsv` 记录逐步目标量，`group_exposure.tsv` 按背景主题记录，`extra_docs.npy` 列出 C 增加的文档 ID。计划参数还包括 `--window`、`--steps`、`--tail`、`--factor`。

在评测节点运行 `bash data_mixing/pilot_eval.sh "$RUN_PREFIX" AE`，也支持 `ABC`、`AEBC`、`AEBCD`、`D`。对应任务为代码的 MMLU 高中计算机科学、问答的 GSM8K、商业的 MMLU 专业会计。R2 另有 `benchmark_small`。已有 A/E/B/C 的历史前缀可以单独补 D，下面两个命令可附加 `--dry-run`。

```bash
runs=/fast/users/zhuangxinlin/ckpts/runs
python -m data_mixing.pilot_submit d --cohort "$runs/pilot_c11-code_r1m1_5600_12cd9"
python -m data_mixing.pilot_submit d --cohort "$runs/pilot_r2_c11-code_88bf370c6e29cb11"
```

`D_comparisons.tsv` 给出 `(D − B) − (E − A)`。负值表示双倍权重下摊匀样本带来的损失降幅更大。需结合 A 的原始步覆盖、P95 间隔和每步目标量波动读取。[预实验数据](report/2026-12-14/data/pilot.csv)

<a id="duration"></a>

## R2 长程训练与代码加量时机

执行 `python -m data_mixing.r2_tpp50` 提交 CPU 准备，再依次使用 2 节点各 4 卡训练。脚本复用已生成的冻结计划、已排队作业和已完成阶段。

| 分支 | 起点 | 终点 | 处理 |
|---|---:|---:|---|
| 共享前缀 | 8,800 | 21,040 | 原配比 |
| A | 21,040 | 27,500 | 原配比 |
| C-short | 21,040 | 27,500 | 前 960 步代码翻倍 |
| C-long | 8,800 | 27,500 | 前 13,200 步代码翻倍 |

两条 C 分支从第 21,041 步起读取相同的数据块。第 22,000 步之后三组恢复相同自然数据流。学习率在稳定段为 0.002，之后按 TPP50 的 minus-square-root 计划降至零。日志中的 55,000 是父采样计划长度，实际终点是 27,500。

计划 `$OUT_ROOT/pilot_plans/r2_c11_tpp50_duration_v1/plan.json` 用 16 步窗口分配额外代码。凡 A 到终点曾部分或全部读过的文档、相同 token 序列和目标验证集重复项均排除。先为 `target_large` 留出至少 1,000 篇、100 万 token，再打包额外数据。原 38 篇的 `target` 继续保留。

`$OUT_ROOT/runs/r2_c11_tpp50_<plan id>` 下的 `jobs.tsv` 记录作业，`target_large.tsv` 和 `target.tsv` 记录验证损失。三组的 22,000 和 27,500 步均须有验证结果才能进行下游评测。`benchmark_small/scores.tsv` 为 12 项零样本测试，`benchmark_code/scores.tsv` 为贪心解码的 HumanEval 零样本及 MBPP 三样本 pass@1。离线数据准备命令如下。

```bash
EVAL_DATASETS="openai/openai_humaneval google-research-datasets/mbpp" EVAL_METRICS=code_eval \
    bash ladder/eval/download_datasets.sh
```

[两个检查点的下游结果](report/data/timing_eval.csv) · [全部验证轨迹](report/data/validation.csv)

<a id="anneal"></a>

## 衰减期单域续训

[r2_anneal.py](r2_anneal.py) 复用 A 的第 22,000 步检查点、学习率进度、全局批量和并行方式，训练到 27,500 步。默认 `c11` 的 A2 重放原顺序，B 调整权重，Burst 将每 20 步窗口的目标块集中到中间。`C-rep` 重复 A 在本阶段实际读取的目标标签片段，`C-fresh` 在相同替换位置加入未见文档。后者排除 A 到终点可见的所有文档和验证集内容重复项。

| `--experiment` | 领域与倍率 | 本组训练 | 主要对照 |
|---|---|---|---|
| `c11` | 代码 2× | A2、B、Burst、C-rep、C-fresh | 同顺序 A2 |
| `c11x3` | 代码 3× | C-fresh | 长程 A |
| `c06` | 研究类 2× | A2、B、C-rep、C-fresh | 同顺序 A2 |
| `c11s2`、`c06s2` | 代码、研究类 2×，顺序 2 | 各自 A2、B、C-rep | 第二种顺序的 A2 |

代码可用新数据约 24.4M token，3× 需要约 19.35M。研究类取科学研究与电子技术整个 c06，单独构建 `target` 和 `target_large`，并评测其他 19 类。`group_tokens` 记录原顺序与替换后各主题实际份额。

### 提交流程与输出

下面是独立的提交示例。CPU 准备作业调用 [anneal_plan.py](anneal_plan.py)，生成各分支的排列、额外缓冲区和损失权重，默认并行提交训练。标准队列和 idle 队列示例选择其一。

```bash
python -m data_mixing.r2_anneal --dry-run   # preview the graph
python -m data_mixing.r2_anneal             # CPU planning job, then all arms
# ANNEAL_QOS=polaris_idle python -m data_mixing.r2_anneal   # 标准队列的替代示例
```

```bash
python -m data_mixing.r2_anneal --experiment c06 --dry-run
ANNEAL_QOS=polaris_idle python -m data_mixing.r2_anneal --experiment c06
ANNEAL_QOS=polaris_idle python -m data_mixing.r2_anneal --experiment c11x3
```

每组输出前缀为 `$OUT_ROOT/runs/r2_<experiment>_anneal_<plan id>`。每个分支约需 2.3–2.5 小时。CPU 报告依赖该组训练成功。启用下游评测的组另有单卡作业。

| 文件 | 核查内容 |
|---|---|
| `cohort.json`、`jobs.tsv` | 计划、冻结对照目录、作业编号及依赖 |
| `anneal.tsv` | 每 500 步的未加权损失。`minus_A` 只在与 A 共用验证集时有值，`minus_A2` 需要对应的 A2。代码 3× 无独立 A2 |
| `benchmark_small/scores.tsv` | 第 27,500 步 12 个正式任务及等权均值 |
| `bench.tsv` | 筛选题的逐项分数和九项汇总 |

<a id="order"></a>

### 第二种数据顺序

`anneal_plan.py --order-seed 2` 打乱同一批自然数据块。B 按原位置查找标签，C 在新顺序中重新选取纯背景位置。起点和验证集保持不变。`minus_A` 衡量换顺序后的变化，`minus_A2` 衡量当前顺序内的干预效果。

`ANNEAL_SERIAL=1` 让组内作业串行。`ANNEAL_AFTER` 在串行时约束首个作业，在并行时约束所有分支。以下示例在第一组提交后，将 `LAST_C06S2_JOB_ID` 设为该组最后一个训练作业编号再执行第二行。

```bash
ANNEAL_SERIAL=1 python -m data_mixing.r2_anneal --experiment c06s2
ANNEAL_SERIAL=1 ANNEAL_AFTER="${LAST_C06S2_JOB_ID:?set the training job ID}" python -m data_mixing.r2_anneal --experiment c11s2
```

<a id="spacing"></a>

## 改变重复间隔

`--dry-run` 只预览。`--check-spacing` 在 Polaris 上读取已有计划、起点、验证集、筛选题哈希、替换位置和块编号，不提交训练。实际间隔由 [repeat_spacing.py](repeat_spacing.py) 按标签位置计算，包括 [PilotDataset](pilot_dataset.py) 的一位偏移、块边界和循环回绕。

### 固定研究类 2× 的额外块

`c06gap` 复用 `C.npy` 和 `extra_rep.npy`，负块 ID 循环平移半个窗口。`C-rep-window` 在每 20 步内平移，`C-rep-half` 在全程平移。第二种顺序的对应入口为 `c06gap2w`、`c06gap2h`。下例第一行只检查，第二行会串行提交。

```bash
python -m data_mixing.r2_anneal --experiment c06gap --check-spacing
ANNEAL_SERIAL=1 python -m data_mixing.r2_anneal --experiment c06gap
```

<a id="intermediate-repeat-gaps-on-both-c06-orders"></a>

### 两种顺序的中间间隔扫描

每个标称间隔 G 使用长度 2G 的窗口，将不足一个窗口的余数置于中间。原始块集合、替换位置、逐步目标数量和块内上下文固定。检查要求没有同一步重复，且中位数相对标称值的偏差不超过 2%。

| 分支 | 完整窗口 | 中间窗口 | 顺序 1 中位数 [P5, P95] | 顺序 2 中位数 [P5, P95] |
|---|---:|---:|---:|---:|
| `C-rep-gap100` | 27 × 200 | 100 | 100 [99, 101] | 100 [99, 101] |
| `C-rep-gap500` | 5 × 1,000 | 500 | 500 [251, 503] | 499 [251, 503] |
| `C-rep-gap1000` | 2 × 2,000 | 1,500 | 996 [749, 1,003] | 997 [748, 1,003] |

```bash
python -m data_mixing.r2_anneal --experiment c06sweep --check-spacing
python -m data_mixing.r2_anneal --experiment c06sweep2 --check-spacing
```

去掉检查参数后，每种顺序默认并行训练三个新模型，仅对新模型评测。报告直接读取同顺序对照及已完成的窗口和半阶段组。`cohort.json` 中 `spacing[arm].seen_labels` 给出各检查点和中点见过的不同原始标签位置数。

<a id="extensions"></a>

### 固定首次出现、跨领域与跨倍率

每个入口增加一个独立八卡分支，复用冻结计划。问答、商业及研究类其他倍率的原始对照来自带日期的历史目录，无法用这些新入口重建。可通过 [runs.csv](report/data/runs.csv) 核对原始目录与计划哈希。

```bash
python -m data_mixing.r2_anneal --experiment c06late --dry-run
for experiment in c06late c06late2 c11long c11long2 c01long c05long c06dose15 c06dose2 c06dose3
do
    python -m data_mixing.r2_anneal --experiment "$experiment" --check-spacing || break
done
```

| 主要比较 | 入口 | 新分支 | 对照与口径 |
|---|---|---|---|
| P0 固定首次出现 | `c06late`、`c06late2` | `C-rep-late` | 对同顺序半阶段。保持前 85,677 个额外块，只把后 85,677 个左移 42,838 位。检查每个移动块在新旧位置都晚于对应自然标签 |
| P1 跨领域 | `c11long`、`c11long2`、`c01long`、`c05long` | `C-rep-half` | 对同顺序原重复和 B。问答取整多出的 1,841 个标签会有第三次出现，轮转切点移动一个块以分开两份副本。代码第一顺序只收集验证损失 |
| P2 跨倍率 | `c06dose15`、`c06dose2`、`c06dose3` | `C-rep-sixth` | 复用 2× 的 171,354 个完整块。1.5× 隔块取样，2× 互换相邻的六分之一，3× 在每个半阶段交错放入另外两段的副本。对同倍率 B 和共用 A2 |

训练前还会再检查一次对照。P0 读取 `minus_C-rep-half` 和 `delta_vs_C-rep-half`。P1、P2 同时核查 `minus_B`、`minus_C-rep` 和 `minus_A2`。具体间隔、百分位数、逐步覆盖和顺序哈希见[排程表](report/data/spacing.csv)，解释见[间隔专题](report/spacing.md)。

<a id="joint"></a>

## 三域联合配比

**问题**　代码、问答、商业一起增加到约两倍时，每个领域能保留多少单独增加时的收益？优先看各域的 `target_large`，再检查 `all`、其余 17 个聚类和下游任务。第一轮沿用三个领域都有的自然顺序，研究类保持背景采样。

四个 R2 分支都从 TPP50 的 A 在第 22,000 步的检查点出发，训练到第 27,500 步。每步 256 个 4,096 token 的块，共 5,767,168,000 个训练标签。下表是两组重复实验的排程，间隔按标签统计。取整到完整块会使实际倍率略偏离 2。

| 领域 | A2 份额 | 重复后份额 | 额外块数 | 长间隔中位数（步） | 单域长间隔相对 A2 的目标损失变化 |
|---|---:|---:|---:|---:|---:|
| 代码 c11 | 0.1677% | 0.3354% | 2,361 | 2,712 | −0.044723 |
| 问答 c01 | 0.9549% | 1.9099% | 13,446 | 2,762 | −0.017183 |
| 商业 c05 | 3.7171% | 7.4341% | 52,336 | 2,745 | −0.021257 |
| 合计 | 4.8397% | 9.6794% | 68,143 | | |

- **A2** 以原配比重跑，给三套目标验证集提供同一次训练的基线。
- **B** 保持 A2 的数据和顺序，三个领域的目标标签权重都为 2。背景标签权重约为 0.949141，使整个衰减期的权重总和保持不变。
- **C-rep** 逐域复用单域原重复的额外块，按原顺序放回对应训练步。
- **C-rep-half** 与 C-rep 使用相同的替换位置和块集合。各域独立轮转约半个阶段，保留问答缓冲区绕回时的切点修正。

[联合排程](joint_plan.py)复用 `r2_c11_anneal_v1`、`r2_c01qa_20261214` 和 `r2_c05biz_20261214`。任一域含目标标签的原始块都保留。先锁定可沿用的替换位置，再把冲突的 9,359 个位置移到同一步的纯背景块。每域每步的新增块数和每份副本的训练步保持不变。每个额外块单独保存 4,097 个 token，保留最后一个预测标签。计划目录的 `exposure.tsv` 给出逐步原始量和重复后总量，`plan.json` 记录来源、间隔和位置调整数。

### 预检和提交

在 Polaris 的 Megatron 环境中运行。无参数等价于 `--dry-run`。`--check-spacing` 只读检查起点、输入计划、标签区间、间隔、验证文件和单域对照。只有下面的最后一条命令提交作业。

```bash
bash data_mixing/r2_joint.sh --dry-run
bash data_mixing/r2_joint.sh --check-spacing
bash data_mixing/r2_joint.sh --submit
```

一个 CPU 作业生成 `$OUT_ROOT/pilot_plans/r2_joint_anneal_v1`，随后四个训练作业默认并行，每个两节点、每节点四卡。全部成功后启动 CPU 汇总和单卡评测。可沿用 `ANNEAL_SERIAL=1`、`ANNEAL_AFTER` 和 `ANNEAL_QOS`。重提时核对计划哈希和实验元数据，复用排队中的作业并跳过已有完成标记的分支。

### 读联合结果

在 `$OUT_ROOT/runs/r2_joint_anneal_<计划哈希前12位>/` 查看结果。每 500 步评测全量、八个主题、三组大小目标集及其余 17 个聚类，共 32 套。代码沿用 TPP50 的目标集，问答和商业沿用各自单域计划的目标集。

| 文件 | 先看什么 |
|---|---|
| `anneal.tsv` | 各域 `target_large_c11`、`target_large_c01`、`target_large_c05` 的 `minus_A2`、`minus_B` 和 `minus_C-rep`。负值表示损失更低。`target_large_mean` 和 `other17_mean` 分别对三个目标和其余 17 个聚类等权平均 |
| `joint.tsv` | 终点的 `joint_minus_reference` 等于联合变化减去同方法的单域变化，两边都先减各自 A2。目标列为正表示联合增益减弱。`all` 用三项单域变化之和作参照，仅供检查偏离程度 |
| `benchmark_small/scores.tsv`、`bench.tsv` | 12 项准确率均值和九项非标签任务指标，分别对 A2、B、C-rep 配对 |

[单域终点](report/data/endpoints.csv)和[顺序哈希](report/data/spacing.csv)按[计划 ID](report/data/runs.csv)核验，对照值随 `cohort.json` 保存。联合训练让三个领域共享被替换的背景预算，当前仅测一种数据顺序，单域差值之和不能直接解释为独立效应。
