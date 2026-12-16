# ClimbMix 数据准备与验证

[项目首页](README.md) · [研究报告](report/README.md) · [结果表与字段](report/data/README.md) · [实验手册](EXPERIMENTS.md)

从仓库根目录运行命令。先确认使用哪条数据流。

| 用途 | 数据 | 从哪里开始 |
|---|---|---|
| 搜索或更换训练权重 | 按聚类存放的 `climbmix_pool` | [建池、取样与核验](#pool) |
| 训练前就确定文档集合与重复次数 | 固定的 `climbmix_m1_200b` | [构建文本、搬运与分词](#fixed) |
| 复现单域实验 | v1 50B 合并流 | [验证集](#v1) · [续训](EXPERIMENTS.md#pilot) |
| 新配比与本地检查 | 计划、输出与约束 | [输出结构](#layout) · [测试](#tests) |

数据构建使用 [ClimbMix v1 m1 参考值](configs/climbmix_v1_m1_reference.json)，不依赖外部预训练流水线。按聚类建池后，换配比只需改训练权重。固定配比则先生成含重复文档的 Parquet，再按 tokenizer 家族分别分词，确保不同模型读取同一批文档。

<a id="pool"></a>

## 在 Polaris 按聚类建池

[原始清单](configs/climbmix_v1_m1_reference.json) 对应 `gvlassis/ClimbMix` 版本 `15905979e830`，共 3,313 个 Parquet 文件、约 962.8 GB。每个聚类去掉头部 v1 验证文档和尾部约 5M token 的主题验证文档后，按流顺序保留训练文档，每篇一次。总量约 347.4B Llama 3 token。

### 选择存储方式

| 条件 | `STORAGE=disk` | `STORAGE=s3` |
|---|---|---|
| 原始文件 | `hfd.sh` 下载后逐文件核对大小与哈希 | 从 hf-mirror 流式写入个人前缀，写入时和写入后校验 |
| 本地 `/fast` 容量 | 约 963 GB，另加每个分词家族约 1.4 TB | 约 0.5 GB 的计划和验证文本，另加实际取回的分片 |
| 分词产物 | 每个聚类一个前缀 | 每片最多约 80 GB |
| 训练前 | 直接读 `OUT` | 先用 `fetch` 取回所需部分 |

激活 Megatron 环境，按顺序提交下面的步骤。`sbatch` 只返回作业编号，等上一步成功后再运行下一步。磁盘模式可略过最后的 `fetch`。

```bash
source /fast/users/zhuangxinlin/envs/megatron/bin/activate
export STORAGE=s3
STEP=download sbatch --cpus-per-task=32 --mem=64G --job-name=pool-download data_mixing/pool_polaris.sbatch
STEP=text sbatch --job-name=pool-text data_mixing/pool_polaris.sbatch                  # plan + build + verify
FAMILY=llama3 STEP=tok sbatch --job-name=pool-llama3 data_mixing/pool_polaris.sbatch   # ~4 h on 64 CPUs
FAMILY=llama3 TOKENS=1e9 bash data_mixing/pool_polaris.sh fetch     # first 1B tokens of every cluster, ~80 GB
```

`plan.json` 只记录源文件和行区间。`build` 只写出验证文本，[pool_tokenize.py](pool_tokenize.py) 直接读原始文件生成各训练前缀。计划检查聚类行数和字节数，分词检查文档数和 UTF-8 字节数。生成各聚类前先核对同一分词家族的 `val/all` 与 v1 `val_all` 逐字节相同。

重复运行同一步可恢复。磁盘模式的 `tok` 和 `fetch` 默认保留 `MIN_FREE_GB=100`。`TOKENS` 按聚类计，小聚类取全部。较小的下载是较大下载的前缀。训练需求超过某个聚类的库存时，BlendedDataset 会重复读取。

### 将数据池交给训练程序

| 文件 | 用途 |
|---|---|
| `clusters/cluster_XX-NN` | 各聚类的 Megatron 数据分片 |
| `val/all/val`、`val/<group>/val` | 全量与八个主题验证前缀 |
| `manifest_pool.json`、`domains.json` | tokenizer 检查与聚类归属、原配比、token 数和分片清单 |
| `train_data_m1.txt`、`valid_sets.tsv` | 原配比的 `TRAIN_DATA` 和启用 `VAL_GROUPS=1` 后的 `VALID_SETS` |

用 [pool_weights.py](pool_weights.py) 调整主题份额时，主题内按 m1 比例拆分到各聚类。下面的示例会按 2B 训练预算检查各聚类的实际读取次数。将 `POOL` 设为本地训练池路径。

```bash
export TRAIN_DATA="$(python data_mixing/pool_weights.py --pool "$POOL" --train-tokens 2e9 --groups '{"education": 0.4, "computing": 0.6}')"
```

接下来可做[整体配比筛选和跨规模验证](EXPERIMENTS.md#regmix)。

<a id="fixed"></a>

## 固定配比 `climbmix_m1_200b`

需要显式构建训练文本时使用[固定配比配置](configs/mixes/climbmix_m1_200b.json)。它沿用 v1 的聚类权重（α = 0.5）。200B 是 Llama 3.1 的目标 token 数，覆盖 R3 的 94.4B 和 R4 的 178.3B 训练预算。按该计划估算，有 13 类需要重复，c15 最多约 3.35 遍，总重复量约 23B（11.5%）。

无需读取源数据即可估算各聚类配额和遍数。

```bash
python data_mixing/mix_text.py estimate --spec data_mixing/configs/mixes/climbmix_m1_200b.json
```

### 1　确定文档边界

每个聚类按文件名和行顺序读取非空 `text`，跳过 null 和空串。头部保留 v1 的 `val_docs` 篇，尾部按字节配额保留完整文档，中间区域可训练。每类的训练字节配额为 `权重 × 目标训练 token 总数 × 参考字节数/token`。达到配额时保留越过边界的整篇文档，用完一遍后回到训练区起点。

- `val/all` 沿用 v1 的 16,228 篇文档及顺序，约 10M token。
- `val/<group>` 取每个聚类尾部约 5M token，按[八个主题](configs/climbmix_groups_v1.json)合并，合计约 100M token。它与下文的 v1 主题拆分使用不同文档。
- 训练区第一遍 `e0` 以 v1 50B 训练文档开头。整文件优先直接复制，只有边界文件切片。源文件的行组过大时，可用 `--rechunk` 和 `row_group_rows` 重写全部行组。

### 2　在 orion 生成和核验文本

```bash
bash data_mixing/run_orion.sh test        # first time: the end-to-end test on synthetic parquet
bash data_mixing/run_orion.sh plan        # minutes: footers, indexing, cuts, hash checks
bash data_mixing/run_orion.sh build       # copying; re-run the same command after an interruption
bash data_mixing/run_orion.sh verify      # files.sha256, manifest.json, _DONE
```

默认 `SRC=/mnt/oss-zhuangxinlin/ClimbMix`、`OUT=/mnt/oss-zhuangxinlin/climbmix_mix/m1_200b`、`WORKERS=64`。`TOKENIZERS` 默认用 llama3 和 qwen3 估算。`plan` 检查源文件行数和字节数、头部验证的字节数及 SHA-256、合并验证顺序、v1 训练覆盖和 `max_epochs`。

`verify` 成功后最后写入 `_DONE`。重新构建或核验失败会清掉该标志。只在 `_DONE` 存在时复制 `OUT` 到 Polaris 的 `/fast/users/zhuangxinlin/data/climbmix_mix/m1_200b`，排除 `.cache/`。

<a id="layout"></a>

### 3　检查输出结构

```
plan.json                                 operations, cuts, hashes, estimates (written by plan)
train/cluster_XX/e<p>_<source file>.parquet   pass p of cluster XX: source files copied whole, sliced at the cuts
val/all/val.parquet                       v1 val_all (text, cluster_id)
val/<group>/val.parquet                   tail validation documents of the group's clusters, shuffled
files.sha256  manifest.json  _DONE        written by verify
.cache/                                   footer + index caches: do not copy
```

### 4　在 Polaris 分词

每个 tokenizer 家族一个 CPU 作业。先激活 Megatron 环境。最后的 `cleanup` 会删除训练分片，等对应家族的 `report.json` 中 `ok` 为真后再执行。

```bash
mkdir -p /fast/users/$USER/runs                   # SLURM logs: /fast/users/<user>/runs/<job name>-<jobid>.out
FAMILY=llama3 sbatch data_mixing/test_polaris.sbatch                            # first time: tests (CPU only)
FAMILY=llama3 sbatch --job-name=tok-llama3 data_mixing/tokenize_polaris.sbatch  # verify..report, 128 CPUs
FAMILY=qwen3  sbatch --job-name=tok-qwen3  data_mixing/tokenize_polaris.sbatch  # in parallel
# later: FAMILY=deepseek TOK=/path/to/its/base/tokenizer sbatch --job-name=tok-deepseek ...
```

[tokenize_polaris.sh](tokenize_polaris.sh) 依次验证文件哈希、分词、合并训练前缀、检查索引并生成报告。`ladder/data/tokenize_dataset.py` 复用文本目录结构，`val/<name>/val` 可直接作为 Megatron 前缀，训练数据合并成 `train_merged`。

每个计划文件都应有一致的文档数和 UTF-8 字节数，合并前后训练 token 总数相同，`val/all` 应与同分词家族 v1 数据逐字节相同。分词前字节换算只用于估算，最终使用报告的实测 token 数和份额。200B 训练数据在清理前，分片和合并前缀分别约占 0.8 TB。

核验通过后，需要回收空间时单独运行 `FAMILY=llama3 bash data_mixing/tokenize_polaris.sh cleanup`。

### 5　接入固定配比训练

以报告输出的变量为准，Llama 3 示例见下。`ladder/train.sh` 默认使用 `$DATA_ROOT/train_merged`。

```bash
export DATA_ROOT=/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_m1_200b
export VALID_DATA="$DATA_ROOT/val/all/val $DATA_ROOT/val/science_nature/val $DATA_ROOT/val/consumer/val \
  $DATA_ROOT/val/games_arts/val $DATA_ROOT/val/health/val $DATA_ROOT/val/education/val $DATA_ROOT/val/society/val \
  $DATA_ROOT/val/business/val $DATA_ROOT/val/computing/val"
export VALID_NAMES="all science_nature consumer games_arts health education society business computing"
```

合并文件按聚类排列，由 Megatron 每轮的文档洗牌混合。使用独立验证集时省略 `--split`，首次训练核对日志中的训练集 `total number of epochs: 1`。多验证集的 TensorBoard 标签为 `lm loss validation-<name>`，跨 R1/R2 对照时读 `-all`。每次评估约 110M token，`EVAL_INTERVAL=500` 时额外开销约为 R4 的 3.5% 和 R3 的 4.7%。

新配比在 [configs/mixes](configs/mixes) 写配置。`weights` 支持 `"reference"`、`{"alpha": a}` 或 `{"explicit": {"<cluster>": w}}`，同时设置 `train_tokens`、`max_epochs`、`val_tail_tokens_per_cluster`。在 orion 用新的 `SPEC` 和 `OUT` 执行相同流程。相同参考数据和尾部配额下，验证集与训练权重无关。

<a id="v1"></a>

## v1 50B 的主题验证集

[v1_val_groups.py](v1_val_groups.py) 直接合并已有 `val/cluster_XX/val` 索引，无需重新分词。它先对照参考文档数，再用 token 哈希确认 20 类验证文档合起来与 `val_all` 完全对应。已有的 llama3 和 qwen3 结果可直接复用。再次执行会改写对应文件。

```bash
# per family, seconds (done for llama3 and qwen3 on 2026-11-29; running it again rewrites the same files)
FAMILY=llama3 STEP=v1groups sbatch --job-name=v1g-llama3 --cpus-per-task=8 --mem=32G --time=00:30:00 \
    data_mixing/tokenize_polaris.sbatch
# training: val_all plus the 8 groups
VAL_GROUPS=1 CONFIG=llama3_r1 OPT=muon LR=2.8e-3 sbatch --nodes=1 ladder/launch/slurm.sbatch
```

输出为 `<v1 root>/val_groups/<group>/val.{bin,idx,json}` 和 `valid_sets.tsv`。启用 `VAL_GROUPS=1` 后，启动器将其作为 `VALID_SETS` 交给训练脚本。日志中 `all_<group>` 表示从 v1 `val_all` 拆出的子集，和基于尾部文档的 `<group>` 分开读。需要在 R3/R4 上同时评估两套时，用 `VALID_SETS` 逐行列出名称与前缀。

- Llama 3 的科学与自然、游戏与艺术、教育与人文各约 2M token，健康、社会、计算机各约 1M，消费和商业各约 0.5M。
- 各主题独立打包为 4,096 token 样本，按 token 加权的组均值与 `all` 可能略有差异。标准全量验证中，数据并行的尾批补齐会让小组的相邻评估波动约 0.005–0.01 nats/token。单域预实验会屏蔽填充。
- 每次同时验证约 20M token。在每步约 1M token、每 500 步验证一次的设置下，额外开销约 0.7%。训练样本顺序不随验证集改变。

<a id="tests"></a>

## 测试与核验

在仓库根目录运行。纯 Python 检查覆盖计划与文件校验，Parquet 端到端测试需要 pyarrow 和 NumPy。真实 tokenizer、评测题和对象存储测试使用各自的环境变量。

```bash
python data_mixing/tests/test_mixlib.py         # stdlib: plans vs a brute-force reading (mix and pool), frozen numbers
python data_mixing/tests/test_polaris_tools.py  # stdlib: verify_files, report_tokenized, check_download, pool layout
python data_mixing/tests/test_parquet_e2e.py    # pyarrow + numpy: plan/build/verify/resume on synthetic parquet
python data_mixing/tests/test_bench.py          # stdlib parts of the bench target; DM_TOKENIZER=... adds torch scoring,
# DM_TOKENIZER=... DM_EVAL_DATA_DIR=... <vllm python> also checks the scores against lm-eval and builds real items
DM_TOKENIZER=/path/to/tokenizer python data_mixing/tests/test_parquet_e2e.py   # + tokenize, compared with ladder/data
# DM_S3_ROOT=s3://bucket/users/<you>/dev/<new name> also runs the pool part on the object store
```

在 Polaris 可运行 `FAMILY=llama3 sbatch data_mixing/test_polaris.sbatch` 或 `STEP=test sbatch data_mixing/pool_polaris.sbatch`。测试会使用 Megatron 环境并包含真实分词。日志成功标志为 `all data_mixing tests passed`。本地 pytest 可以用 `python -m pytest -p no:cacheprovider -o addopts="" data_mixing/tests`。
