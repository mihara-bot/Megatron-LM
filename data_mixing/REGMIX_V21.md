# ClimbMix v2.1 · 200B RegMix

v2.1 只调整聚类配比。沿用 Llama 3 tokenizer、EOS 和 v1 验证集。每个实验的 200B 是配额设计的基准。实际训练使用按同一比例缩小的库存和预算。等 R1、R2 验证后再确定正式配比。文档质量评分留给 v2。

## 实验和数据

[96 次实验](configs/sweeps/regmix_v21.csv) 的 1–20 列是含重复部分的每类目标 token 数。每行合计 200,000,000,000，逐类覆盖 [v1 训练边界](configs/climbmix_v1_m1_reference.json)。[库存快照](configs/regmix_v21.json) 来自 Polaris Llama 3 分词池，旧版合计 49,912,659,686 token。除 M1 外，每类最多两遍，总重复量不超过 M1 的约 22.93B。

| 阶段 | 实验 | 目的 |
|---|---|---|
| A | 8 个参照，8 个 M1 近邻，8 个低重复，8 个单遍 | 初筛全局配比 |
| B | 8 个参照换种子，12 对组内交换 | 检查训练波动和组内差异 |
| C | 16 个 M1 近邻和 16 个变化更大的配比 | 用种子 1234 验证回归预测 |

A、B 共 56 个独立配比。`cap125` 表示按 M1 权重分配并将每类上限设为 1.25 遍，直到预算用完。`power070` 按实际库存的 0.70 次幂分配。B 的每对实验匹配八主题权重和 200B 总重复量，重复可能落在不同聚类。比较时使用实际读取量。

## 在 Polaris 准备和训练

从仓库根目录运行。默认只选 A。先在本地看计划，`plan` 不访问集群。CPU 建池作业直接读取个人对象存储中的 `megatron_data/llama3/climbmix_pool`。它验证源清单、逐类旧文档结束位置和完整 val_all，将旧文档和剩余文档分开按 token 分层抽样。65M 池约 1.81B token，训练数据约 7.24 GB，分片共用，另存每个实验的文档序列。

```bash
export STAGES=A,B
bash data_mixing/regmix_v21.sh plan
source /fast/users/zhuangxinlin/envs/megatron/bin/activate
mkdir -p logs /fast/users/$USER/runs
STEP=regmix_v21 sbatch --job-name=v21-pool --cpus-per-task=16 --mem=64G data_mixing/pool_polaris.sbatch
```

等 CPU 作业成功后运行预览。预览校验清单、训练预算、数据池标识及全部文档索引的 SHA-256。只有 `submit` 提交 GPU 作业。默认使用 8 个单 GPU 的 polaris_idle 作业，每个顺序训练 8 个配方。可设置 `JOBS`。若分开运行 A/B，分别指定 `STAGES=A` 和 `STAGES=B`，同一池后续新增清单只需要 `prepare`。预览及提交时须与建清单时使用一致的阶段和顺序。

```bash
export STAGES=A,B
bash data_mixing/regmix_v21.sh preview
bash data_mixing/regmix_v21.sh submit
```

`SCALE=proxy` 使用 65M、Muon、LR 0.006、4,000 步，每步 64 × 4,096 token。每个聚类先选入全部缩小版旧文档，再按固定随机顺序补充。训练按种子混排，按各聚类的 token 进度交错读取，一遍耗尽再按同顺序重复。整篇文档导致的预算尾差由剩余库存最大的聚类补齐，最后一篇可截断。GPT 的额外标签 token 不计入训练预算。

- `POOL` 默认位于 `/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_regmix_v21_proxy`。`pool.json` 保存源行区间。`plans/<name>/plan.json` 保存每类实际读取量和重复量。`documents.npy` 是训练顺序。训练只替换当前 GPTDataset 的训练索引，保留原有验证和断点恢复。
- `OUT_ROOT` 默认位于 `/fast/users/zhuangxinlin/ckpts/mix_v21`。每个实验的 `runs/mix_<name>/` 保存计划标识、HF 权重、下游评分和完成标志。训练日志为 `logs/mix_<name>.out`。同一配方名和种子绑定一个计划，换配额需更名。
- 使用 v1 完整 `val_all`、八个主题各约 2M token 的验证子集以及二十个 v1 聚类验证集。完整 `all` 与部分历史扫描使用的 2M 子集有差异。按同一池的 M1 做对照，另报二十类按冻结 M1 权重汇总的损失。

## OSS 与共享盘

通过 `regmix_v21.sh` 启动时默认开启 `V21_OSS=1`。CPU 建池前在个人 OSS 前缀写入并读回库存清单。每组评测完成后，把 HF 权重、TensorBoard、命令、日志、评分、计划和文档索引上传至 `mine/experiments/regmix_v21/<run>/<plan-id>/<generation>/`。逐文件读回校验 SHA-256，最后写入 `_VERIFIED.json`。本地 `runs/<run>/oss.json` 记录地址和散列，恢复 HF 模型时可用 `polaris-data get` 递归取回对应的 `hf/`。

训练时的共享池和可恢复断点继续放在 `/fast`。采用 `SAVE_KEEP=starts`，成功归档后按原训练流程释放 Megatron 断点，保留本地日志、评分、完成标记和共享池。仅在归档回读成功且本地内容未变时释放该组 HF、TensorBoard 和可重建的数据缓存。归档失败会停止当前作业链，保留本地副本。每个新实验开始前检查 100 GB 和 20,000 个可用 inode 的余量。设置 `V21_OSS=0` 可保留本地导出并跳过 OSS 归档。

## 收集和回归

`collect` 只收集 DONE 且末步验证完整的结果，打印未完成实验。确认 64 项齐全后再做正式拟合。依赖历史数据的特征从仓库内的 65M 扫描结果重建。历史结果只提供预测特征。按配方分五折，同一配方的不同种子、同一对组内交换均留在同折。按各目标的交叉验证 RMSE 在主题、增加重复率、增加组内偏差、再增加历史预测四类岭回归中选取。M1 加权损失没有历史标签。选模分数仅用于筛选，需独立训练验证。

### 复现 C 的配比

A/B 实测的折外 Spearman 相关系数为全量损失 0.874、八主题平均损失 0.857、M1 加权损失 0.548、Choice9 0.044。C 分别按前三项提名 16、8、8 组，继续记录 Choice9。只保留预测全量损失相对预测 M1 上升不超过一个交叉验证 RMSE（约 0.00337）的配比。预测最好的全量损失降幅约 0.00251，也小于该误差，需实测确认。

搜索在 M1 总变差距离不超过 8% 和超过 8% 至 20% 两个范围各评估 10,000 个可行配比，各选 16 个。每个入围配比与 A/B 和其他入围者的总变差距离至少为 2.5%。近邻中留出 4 个名额限制重复率不超过 10%。所有限制按 200B 配额计算，分析实测结果时使用文档取整后的实际读取量。

```bash
source /fast/users/zhuangxinlin/envs/megatron/bin/activate
export POOL=/fast/users/zhuangxinlin/megatron_data/llama3/climbmix_regmix_v21_proxy
export AB_LOGS=/fast/users/zhuangxinlin/Megatron-LM-v21-a7c416cab/logs
STAGES=A,B bash data_mixing/regmix_v21.sh collect
bash data_mixing/regmix_v21.sh fit-c
```

`fit-c` 检查 A/B 的实验身份、评测和完整性，在 `$POOL/search_c` 保存 `predictions.json` 和 `search.csv`，并与仓库中的 C 逐行比较。本地可通过 `AB_RESULTS` 和 `SEARCH_DIR` 指定输入 JSON 与输出目录。复现不修改仓库配方表。

### 只运行 C

复用 A/B 的共享池，跳过建池步骤。默认使用 `polaris_std_shared_scaling_ladder`，8 个单卡作业各训练 4 组。提交前脚本验证计划并探测 OSS 读写。预览只打印提交命令。

```bash
export STAGES=C SCALE=proxy JOBS=8 V21_OSS=1
bash data_mixing/regmix_v21.sh prepare
bash data_mixing/regmix_v21.sh preview
bash data_mixing/regmix_v21.sh submit
```

训练完成后，在 C 的工作目录保留上述 `AB_LOGS`，执行 `STAGES=A,B,C bash data_mixing/regmix_v21.sh collect`。C 从当前目录的 `logs` 读取，A/B 从原工作目录读取。对比时先匹配种子 1234。

R1 和 R2 使用单独的入围配方 CSV，列结构同首轮。切换前取消 `POOL` 覆盖并重新建池。`SCALE=r1` 使用 4 GPU、7,000 步、LR 0.0034。`SCALE=r2` 使用 8 GPU、11,000 步、LR 0.0021。两者均等比模拟 200B 消耗。相同规模各配方共享训练库存和验证集。

本地 CPU 检查需要 NumPy 和 PyArrow，运行 `python -m unittest discover -s data_mixing/tests -p 'test_regmix_v21*.py'`。
