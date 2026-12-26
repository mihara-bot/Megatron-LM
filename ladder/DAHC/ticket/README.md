# Hres lottery ticket 实验

先在训练完成的模型上测替换 Hres 的即时损失，再测试从初始化开始固定置换能否学好，以及置换与初始化种子是否需要匹配。

| 阶段 | 改动 | 默认范围 | 主要读数 |
|---|---|---|---|
| P0 | 冻结模型，成组替换 Hres | 六个 R2 TPP100 终点 | 不同子层集合、不同替换方式的 ΔNLL |
| P1 | 冻结模型，每次只替换一个子层 | 同上，共 272 个子层 | 哪些子层对固定置换敏感 |
| P1 Mean | 冻结模型，逐个子层改用训练集平均矩阵 | 复用已有 P1 的 272 个 Matched 结果 | 静态均值与硬置换在哪些子层有差异 |
| P2 | 从初始化训练，比较七组 | Llama3 mHC-4，两个种子，TPP20 | 同种子下 cross、随机、打乱等相对 matched 的损失差 |
| P3 | 学习混合强度，或从零学习静态软矩阵 | 同 P2，复用 original、matched 和 mean | 逐 token 调节强度的收益，以及无教师静态矩阵与完整动态 mHC 的差距 |

## 先定义置换

矩阵按 H[source, destination] 存储。s00 表示第一层 attention，s01 表示第一层 MLP，之后交替。每个子层有自己的一张矩阵。

- 每个 token 在每一列选权重最大的源流。对同一列的所有 token 投票，得票最多的源流是这一列的众数。比如三列分别选 2、0、1，记为 201，表示输出流 0 读源流 2，输出流 1 读源流 0，输出流 2 读源流 1。
- **Permutation** 要求各列众数互不重复。若重复，记录 `permutation="-"`，在全网替换、单层扫描和训练中使用让均值矩阵上所选权重总和最大的合法置换，结果写入 `selected`。并列时取字典序最小的解。只选 Permutation 的组会排除这些回退子层。
- **Shared** 沿用 [原探针](../dense/README.md) 的保守定义。若每列投给众数的比例为 pⱼ，整张置换同时一致的比例至少为 max(0, 1 − Σⱼ(1 − pⱼ))。要求众数组成置换且这个下界 ≥ 0.90。另记下实际整张命中的比例 `agreement_exact`，无合法众数置换时留空。
- **Shared+Sharp** 还要求锐度 ≥ 0.90。锐度是先跨 token 求平均矩阵，再取每列最大权重并平均。**Fixed90** 则逐 token 判断，要求赢家构成置换且各列最大权重的平均值 ≥ 0.90，再看覆盖最多 token 的同一张锐利置换占全部 token 的比例。

## P0 和 P1

默认模型为 Llama3 的 mHC-3/4 × 初始化种子 1234/5678，及 Qwen3 的 mHC-3/4 × 1234。读取 `~/ckpts/runs/<run>/hf/main_iter55000` 已校验的导出。Qwen3 的 5678 待训练和导出完成后可加跑。

P0 用训练集的 64 × 4096 个输入 token 提取每层的置换和均值。另从验证集抽 64 个块，每块预测 4096 个标签。采样种子 2401。同一模型所有干预与 P1 共用这些验证块。模型保持 eval，所有权重冻结，每次在原始模型上重新前向，读写门继续根据当前输入计算。

| P0 组别 | 替换的 Hres |
|---|---|
| original | 原始逐 token Hres |
| mean | 该子层的跨 token 均值 |
| matched | 该子层的众数置换，必要时回退 |
| identity | 恒等矩阵 |
| random | 固定随机置换，每个子层独立抽一次 |
| shuffle | 同一模型的置换按深度打乱，attention 与 MLP 分开，来源下标不重复且不取自身 |
| uniform | 所有元素为 1/n |

随机和打乱使用种子 2402，在不同干预范围内复用同一份抽样。六个范围分别为全网、Permutation、Shared、Shared+Sharp（文件内记为 near）、前半网和后半网。共 1 + 6 × 6 个条件。空集合复用原始分数，读表时排除 count 为 0 的干预。

P1 每次只在一个子层安装 matched，用独立重算的原模型 NLL 检查 P0 与 P1 的验证块是否对齐。两阶段都以干预减原模型计算 ΔNLL，单位为 nats/token，正值表示变差。95% 区间在相同验证块上配对重采样 2000 次，反映样本变化，未校正多重比较。第一处输入流相同，最后一处马上取流均值，置换在这两处的影响预期很小。单层影响不能简单相加。

### P1 Mean 补测

已有 P0 和 P1 后，单独运行 `p1-mean`。每个模型重新算一次 Original 验证基线，随后每次只将一个子层的 Hres 替换为 P0 的训练集逐元素平均矩阵。所有 token 共用该子层的矩阵，其他子层保持动态。默认六个模型共 272 次单层干预，使用与原 P1 相同的 64 个验证块。无需重跑 Matched，也不影响 P2、P3。

| 配对差值 | 含义 |
|---|---|
| `mean_minus_original` | 固定为静态软混合后的损失增幅 |
| `matched_minus_original` | 固定为硬置换后的损失增幅，来自原 P1 |
| `matched_minus_mean` | 两种静态方案直接比较。正值表示 Mean 损失更低，负值表示 Matched 更低 |

每个差值都按验证块配对计算，`_lo` 和 `_hi` 是各自的 95% bootstrap 区间。例如比较四流 seed 1234 的两个 s33 时，先看 Mean 相对 Original 增加多少，再看 Matched 是否比 Mean 进一步变差。Matched 的逐列众数和 Mean 的最大权重位置可能不同。两项差值可以相加，但不能据此把动态路由与软混合的因果贡献完全分离。

```bash
# 预览单模型短测和六个正式作业。实际提交时分别追加 --submit
python -m ladder.DAHC.ticket.submit p1-mean --smoke --family llama3 --width 4 --seed 1234
python -m ladder.DAHC.ticket.submit p1-mean
# 输出已完成模型的汇总表、总览热图和逐模型曲线
python -m ladder.DAHC.ticket.report p1-mean
```

补测沿用原来的 `--root`。短测需要同一个模型已完成 smoke P1。可以换仓库工作目录，原探针和 HF 实现的代码哈希、模型文件、环境版本和验证块必须与原清单一致。若重算的基线与原 P1 任一块的绝对差超过 1e-5，会停止并报错。新结果单独写入 `probe/<模型>/p1-mean/`，中断后按子层恢复。汇总命令写出 `reports/p1-mean.csv`、`p1-mean_overview.png` 和 `p1-mean_<模型>.png`。总览用以零为中心的色标，橙色为正、蓝色为负。

## P2 和 P3

P2 的 original 保留可训练 mHC。matched、identity、random、shuffle、mean 固定为 P0 的对应矩阵。cross 对调两个初始化种子的置换，例如以 1234 初始化并使用 5678 提取的置换。其余参数正常训练。比较两个方向的 cross − matched，再与 random、shuffle、identity 对照。固定置换可能只改变流编号，只有 matched 稳定优于对照时才有理由继续检验种子特异性。两个种子仅用于初筛。

P3 每个子层分别训练。前两组共用同种子 matched 的置换 P，令 Hres = αP + (1 − α)U，U 的元素均为 1/n。α 接近 1 时趋向硬置换，接近 0 时趋向流平均。

| 组别 | 训练参数与初始状态 | 优先比较 |
|---|---|---|
| `static` | 每子层一个标量 b，α = sigmoid(b)，b 初始为 0 | 与 matched 比较，允许软混合是否有收益 |
| `dynamic` | α = sigmoid(b + 0.01 wᵀx̃)，x̃ 为归一化输入，b 和 w 初始为 0。两种 α 初始均为 0.5 | 与 static 比较，逐 token 调节强度是否有收益 |
| `learnable_static` | 每子层独立学习 n×n 的 B，Hres = Sinkhorn(B)。B 全零初始化，起始为均匀混合，所有 token 共享。无需教师 | 与 original、mean 比较，直接学静态矩阵能否接近动态基线及冻结教师均值 |

所有训练组使用 R2 Muon、GBS 256、MBS 8、数据种子 1234、初始化种子 1234 或 5678。Llama3 峰值 LR 为 2e-3，Qwen3 为 2.8e-3。先完成原始 block 初始化，再裁去各组不需要的 Hres 投影行和偏置，保留动态 Hpre/Hpost。`learnable_static` 把 B 保留在原 FP32 偏置向量中，走 Adam 参数组。这样能对齐本次各组的初始化随机数序列。没有加载历史 step 0 权重，无法保证与历史模型逐位相同。动态 α 的投影与读写门共享投影矩阵，Muon 对整个矩阵的更新可能随行数变化。

采用原生均匀 mHC，TP=PP=1，所有组关闭 fused mHC。固定矩阵作为 buffer 写入 Megatron checkpoint，恢复时仍需要同一份 ticket.json。现有标准 mHC HF 导出器未支持裁剪后的投影。P2/P3 用 Megatron 全验证集的同预算终点 loss 做配对，不能直接和 P0/P1 的抽样 NLL 比数值。

## 提交与恢复

在仓库根目录用已有 Dense P0 文件检查训练计划。下面两行只读本地文件，核对模型、种子、正式 TPP100 终点、文件哈希、P0 条件和矩阵，不写 ticket，也不连接 Slurm。

```bash
python -m ladder.DAHC.ticket.submit p2 --check --probe-root logs/Hres_lottery_ticket/ticket
python -m ladder.DAHC.ticket.submit p3 --check --probe-root logs/Hres_lottery_ticket/ticket
```

`--probe-root` 指向包含 `probe/` 的目录，默认与 `--root` 相同。P2/P3 可直接使用旧版 P0 的完整产物，P1 不参与选取训练矩阵。如果需要续跑旧版 P0/P1 或 P1 Mean，须在生成原清单的代码版本上执行，清单中包含 `experiment.py` 的哈希。

在 Polaris 的仓库根目录激活 `~/envs/megatron/bin/activate`。下列命令只打印计划。正式使用时每次给当前阶段加 `--submit`，检查结果后再进行下一阶段。不要直接复制打印的 sbatch 行，提交器会额外生成并校验 ticket。

```bash
python -m ladder.DAHC.ticket.submit p0
python -m ladder.DAHC.ticket.submit p1
# 先覆盖所有训练路径的保存与恢复，cross、identity、random、shuffle 与 matched 共用固定置换路径
python -m ladder.DAHC.ticket.submit p2 --smoke --seed 1234 --arm original matched mean
python -m ladder.DAHC.ticket.submit p3 --smoke --seed 1234
# 正式训练
python -m ladder.DAHC.ticket.submit p2
python -m ladder.DAHC.ticket.submit p3
```

- P0、P1 每个模型一张 polaris_idle GPU，支持抢占重排。P1 检查同模型的 P0 已完成。先小跑可给两阶段分别加 `--smoke --family llama3 --width 4 --seed 1234`，将校准和验证都缩到 2 × 256，输出独立放在 smoke 子目录。
- P2、P3 每个训练作业用 polaris_std_zhuangxinlin 的 2 节点共 16 卡。默认分别为 7 × 2 = 14 个和 3 × 2 = 6 个作业。训练 smoke 在第 10 步保存，再恢复到 20 步。`learnable_static` 可单独运行，其他组含 original 都会核对正式 P0 的来源，original 保留全动态模型。
- `--budget 20` 从第 8800 步开始衰减到 11000。可单独设置 50 或 100，分别到 27500 和 55000 步。各预算目录独立。选择其他系列或宽度可用 `--family qwen3 --width 3`。cross 需要同架构同宽度两个种子的完整 P0。
- 结果根目录默认 `~/runs/hres_ticket_v1`，用 `--root` 覆盖。重复提交会跳过同名排队作业和已完成目标，未完成的探针按条件恢复，训练走已有 checkpoint。更换代码、数据或权重时使用新根目录。作业号记录在 jobs.tsv，主日志在仓库 logs 下，训练分步日志、ticket 和 checkpoint 在根目录 train 下。无需上传本地热力图或 raw JSON。

## 汇总

```bash
python -m ladder.DAHC.ticket.report p0
python -m ladder.DAHC.ticket.report p1
python -m ladder.DAHC.ticket.report train --budget 20
```

只汇总已有完成标记的模型和组。reports 下的 p0.csv、p1.csv 和每个模型的 PNG 展示干预结果。P1 的 agreement 图只画有合法众数置换的子层。汇总冻结 smoke 时传 `--root "$HOME/runs/hres_ticket_v1/smoke"`。

训练汇总按模型、宽度、初始化种子和预算配对，排除 smoke。以 TPP20 为例，`reports/` 下输出以下文件。

- `train_tpp20.csv` 只取第 11000 步的全验证集 loss。各 `vs_*` 列为当前组减对应基线，正值表示当前组更差，缺少配对基线时留空。
- `curves_tpp20.csv` 合并稳定段和衰减段的训练日志，保留步数、学习率、训练和验证 loss、梯度范数、每步时间、全局 tokens/s。显存记录在各阶段的 TensorBoard 中。
- `diagnostics_tpp20.csv` 来自 rank 0 每次启动的首个训练 microbatch 和每次验证的首个 microbatch。在默认配置下每个子层等距采样 128 个 token，记录平均 Hres 的锐度、各元素相对均值的 RMS、流间差异能量占比 `‖X − mean_stream(X)‖² / ‖X‖²`，以及两个 α 组在前向精度下的 α 均值和标准差。完整平均矩阵保存在每个作业的 `diagnostics/<main 或 tpp20>/` 下。跨步比较优先使用 `split=valid`，这些抽样统计仅用于观察训练动态。
