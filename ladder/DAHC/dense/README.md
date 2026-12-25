# Llama3 / Qwen3 R2 冻结模型的深度探针

目标是检验在均匀宽度模型中压缩流间差异造成的损失，能否预测从头训练的 DA 布局排序。分别测量 mHC-4 的 4→3 和 mHC-3 的 3→2。模型保持原宽度、原读写门和原权重，减少的是写入后可保留的状态维数。实验不能直接估计改变网络宽度后的训练收益或加速比。

## 运行顺序

从 Megatron-LM 仓库根目录运行。只读已校验的本地 HF 权重，使用当前仓库的 LadderMHCForCausalLM，不执行导出目录的 Python 代码。无需重新导出或恢复 Megatron 优化器。以下命令只打印调度计划。

```bash
bash ladder/DAHC/dense/submit.sh --dry-run smoke
bash ladder/DAHC/dense/submit.sh --dry-run pilot
bash ladder/DAHC/dense/submit.sh --dry-run full
```

在 Polaris 目标工作树确认版本后，将对应命令的 `--dry-run` 改为 `--submit`。每个作业使用一张 polaris_idle GPU，支持抢占重排。三个阶段独立调用，不会自动接续。建议依次确认结果再扩大范围。

| 模式 | 范围 | 检查目标 |
|---|---|---|
| smoke | 两架构 mHC-4，TPP100，2+2 个 256-token 块 | 检查模型、数据、校准选层、布局打分与落盘。单独存入 smoke 子目录，不用于结论 |
| pilot | 两架构 mHC-4，TPP100 | Llama3 的 20 层、16 个连续窗口及 Qwen3 的 28 层、22 个连续窗口，另有全网布局 |
| full | 两架构 × mHC-3/4 × TPP20/50/100 | 共 12 个 checkpoint，复用 pilot 结果，已在队列或已有 results.json 的作业会跳过 |

默认使用 `$HOME/envs/megatron/bin/python`，可用 `PROBE_PYTHON` 覆盖。结果在 `$HOME/runs/dahc_dense_probe_v1/<run>/<tag>/`。可通过 `PROBE_ROOT` 指定新的实验根目录。更换参数、代码或权重后使用新目录，避免已完成的作业被跳过。重复执行时检查 manifest，按层恢复校准选层，按干预条件恢复留出打分。每个文件写完后原子替换，只有全部条件完成才写 results.json。

需要其他设置时，可在已分配 GPU 的环境内直接调用。传入的数据参数是 Megatron 索引前缀，省略 .bin / .idx。以下例子额外测量单个子层。

```bash
export CONFIG=llama3_r2
source ladder/launch/job_env.sh
python -m ladder.DAHC.dense.run --family llama3 --width 4 --tpp 100 \
    --train "$TRAIN_DATA" --valid "$VALID_DATA" --out "$HOME/runs/dahc_points" \
    --phases point,layer,window,layout --penalty 0
```

支持 `--init-seed 5678` 选择同名 _is5678 导出，前提是对应导出已完成。使用 `--phases stats` 可只算校准统计和原模型留出损失。默认每卡 batch 2，可传 `--batch 1`。CPU 小模型调试使用 `--device cpu`。

## 数据与对照

- 正式默认从 train_merged 抽取 32 个校准块，从 val_all/val 抽取 64 个留出块。每块连续 4097 个 token，前 4096 个位置预测下一 token。按原始文件顺序打包，保留跨文档预测。没有复用训练 dataloader 的 shuffle，绝对 NLL 不应与训练日志逐位对齐。
- 抽样种子为 2401，块内顺序固定，块间不重叠。同系列各条件、宽度和预算用相同偏移。校准和留出禁止同文件或相同完整块。保存块偏移和 SHA-256，不保存文本。两套 tokenizer 不保证样本一一对应，只在同一模型内计算配对差。
- 实验用验证集与校准集分开。本项目此前已查看过该验证集的训练指标，因此仍需要独立评测验证新布局。不得用留出损失调选层惩罚后再将其称为独立复验。
- 以未干预模型为基线，逐块计算干预 NLL 减去基线 NLL（nat/token），正值表示压缩损害预测。固定块长使序列均值等于 token 加权均值。以块为单位做 1,000 次配对 bootstrap，报告 2.5% 和 97.5% 分位数。这只反映评估块抽样波动，不覆盖初始化、校准集或多重选择的不确定性。

## 干预与可解释性

每层有两个写入点。第 i 层的注意力和 MLP 分别为 2i 和 2i+1，均从 0 编号。观察 H_pre、H_post、H_res 的实际读写映射，在写入完成后采样状态 X。复用 Blueprint 的 q、dynamic_rms 与差异能量公式，注意此处 Gram 取自写入后。记录逐 token 流间余弦的均值，完整 Gram 归一化特征值熵的指数作为有效秩，另保留差异空间谱。

- PCA 使用训练校准样本的平均 XXᵀ/C。Read 使用逐 token 归一化后再平均的读门 r 和平均传输 H。令 U 为最终均值读出向量的外积，从最后一个写入点的 B=U 开始，逆序计算 B[s−1]=r[s]r[s]ᵀ+H[s]B[s]H[s]ᵀ。H 的行是来源，列是去向。visible_energy 为去均值 Gram 与 B 的内积，只描述线性读出代理，未包含后续非线性分支的适应。
- 两种方法都只在零和空间内拟合，保留均值和最大的 n−2 个差异特征方向，丢掉最弱的一个方向。投影用 FP32，回写为原激活类型。最后一次写入紧接流均值读出，投影不会改变理论输出，故跳过此处的重复舍入。末层注意力仍可干预。接近退化的谱会使方向不稳定，应同时检查两种方法。
- point 只编辑一个子层，layer 同时编辑该层两个写入点，window 编辑长度为层数四分之一的连续区间（默认步长 1）。这些局部实验中其余位置保持全宽。window 表示该窗口被压缩。
- layout 则表示指定位置保留全宽、其余位置压缩。flat 全部压缩，Front、Middle、Back 保留第一、第三、第四个四分区，Spread 保留层号模 4 等于 1 的层。只将 mHC-4 的 3.25 状态结果与实际 3.25 流 DA 训练配对。mHC-3 的 2.25 状态结果单列。
- Guided 在训练校准块上再次前向，计算压缩每层导致的 NLL 差 c[i]。动态规划选恰好 L/4 个全宽层，最大化所选 c[i] 之和减去 λ 乘内部宽度切换次数。脚本默认 mHC-4 启用，λ 为 0，等价于按边际代价选层。可通过 PENALTY 设置非负值，单位为每次切换的 nat/token。该近似忽略层间交互。两种方向分别选层，冻结布局后才在留出块评测，不能据此声称从头训练一定有效。

## 汇总

将结果根目录取回本地后运行。训练对照表来自本地 DA-mHC 跨架构报告，省略 --summary 可独立汇总冻结实验。

```bash
python -m ladder.DAHC.dense.report "$HOME/runs/dahc_dense_probe_v1" \
    --summary logs/DA-mHC/cross_arch_20261224/data/summary.csv \
    --out logs/DA-mHC/dense_probe_v1
```

- sites.csv 为逐子层诊断，effects.csv 为干预相对原始模型的损失差和配对区间。
- layouts.csv 的 gain_vs_flat 为全部压缩损失减去该布局损失，越大越好。pairs.csv 为四种人工布局的六个配对差，guided.csv 对照校准选层与各人工布局，差值均为左侧减右侧。
- ranking.csv 仅在提供匹配的已训练 3.25 流基线时生成。对四种布局的冻结 NLL 与实训验证损失取 Spearman 相关，平分使用平均名次。只有四种布局，应结合逐对差值及方向看待。不能用极小的基线损失差作归一化分母。
- manifest.json 记录程序、模型、样本哈希和实验条件，calibration.json 包含投影矩阵，selection.json 记录每层代价和选中的全宽层。各条件 JSON 保留逐块 NLL。不同实验根目录分开汇总。

本地可在有 PyTorch、NumPy、Transformers 5、safetensors 和 pytest 的环境运行小模型 CPU 测试。

```bash
python -m pytest ladder/tests/test_dense_probe.py -q -p no:cacheprovider -o addopts=""
```

## Veit 反向探针

前向压缩估计写入后少保留一个流间差异方向的代价。反向实验在原模型上测量计算分支参与输入梯度的程度。两者使用同一 checkpoint 和同一批验证块的交集。下面的命令默认只预览，把 `--dry-run` 改为 `--submit` 才会占用 Idle 资源。

```bash
bash ladder/DAHC/dense/submit.sh --dry-run --veit smoke
bash ladder/DAHC/dense/submit.sh --dry-run --veit pilot
bash ladder/DAHC/dense/submit.sh --dry-run --veit full
```

每个反向任务读取对应的前向目录。正式提交时，如果前向尚未完成，脚本会给反向作业添加同名对应前向任务的 afterok 依赖。没有唯一的在队前向任务且没有完成结果时会报错。smoke 只检查第一个短块，前向没有逐层扫描，因此不产生相关系数。pilot 和 full 默认取前 16 个 4096-token 块。每块独立建图，参数冻结，仅对输入嵌入输出求导。运行前核对权重、配置、模型代码和样本哈希。每完成一个块就保存结果，支持抢占后恢复。

### 定义与解读

- 依次给注意力和 MLP 编号，Llama3 共 S=40 处，Qwen3 共 S=56 处。保持前向数值不变，局部反传拆成两项。捷径只包含固定 H_res 的直接流传输，分支包含注意力或 MLP，以及 H_pre、H_post、H_res 随输入变化的全部导数。
- g 为平均下一 token 损失对输入嵌入输出的梯度。只在 s 处保留捷径得到 g_skip,s。令 d_s=g−g_skip,s。逐块累加内积后计算 share=⟨d_s,g⟩/‖g‖² 和 norm=‖d_s‖/‖g‖。投影路径长度 P=Σ share，参与重心 C=Σ(s·share)/P，跨深度比较用 C/(S−1)。投影可为负，P 接近零时重心不稳定。all、first、rest 分别使用全部、块首和其余输入位置的梯度，首位置未必是文档开头。repeat 是同一图重复反传相对误差，skip 与 skip_norm 是纯捷径投影和相对范数。
- 对 k=0…S，每块每个长度默认随机选一次 k 个子层只走分支，其余只走捷径。将平均梯度范数乘以组合数 C(S,k)，再沿 k 归一化得到 mass。该分布忽略方向抵消。先看 max_draw_fraction，少量样本主导时需要增加抽样。可用 `python -m ladder.DAHC.dense.veit --forward <run>/<tag> --blocks 32 --draws 4 --out <新目录>` 复测。设 `--draws 0` 仅计算投影参与度。
- 同层注意力和 MLP 的 share 相加，和同一批块上的逐层 PCA、Read 压缩 ΔNLL 分别计算 Spearman 相关。高参与度与高压缩代价同时出现，才支持进一步检查该层的流宽需求。相关性不证明增加流数会带来训练收益。检查 max_nll_difference 以排查单块有梯度前向与原批量推理的数值差异。

默认结果在前向目录的 `veit/` 下。上面的汇总命令会自动识别已完成的反向实验，并额外写出 `veit.csv`、`veit_sites.csv`、`veit_layers.csv` 和 `veit_paths.csv`。CPU 回归测试见 `ladder/tests/test_dense_veit.py`。

## H_res 置换探针

独立脚本 `hres.sh` 在一张 Polaris idle GPU 上顺序跑已校验的均匀 mHC-3/4 HF 导出。覆盖 Llama3 R2 的初始化种子 1234、5678 和 Qwen3 R2 的 1234，每组使用 TPP 20、50、100 的终点。只读验证集，不做训练或干预。每个模型复用上文留出块抽样规则。TPP20 和 TPP50 是单独退火的分支，不能当作 main 的中间快照。

在仓库根目录提交，默认输出目录为 `$HOME/runs/hres_r2_v1`，可用 `HRES_OUT` 指向新目录。若只测一个 checkpoint，在已分配 GPU 的环境中单独执行下方 Python 命令。两种方式任选一种。

```bash
sbatch ladder/DAHC/dense/hres.sh

export CONFIG=llama3_r2
source ladder/launch/job_env.sh
python -m ladder.DAHC.dense.hres --family llama3 --width 4 --tpp 100 \
    --init-seed 1234 --valid "$VALID_DATA" --out "$HOME/runs/hres_example"
```

绘图仅依赖 NumPy 和 Matplotlib ≥ 3.6。将各 checkpoint 的 JSON 放在同一个目录，传入本地路径。

```bash
out=logs/Hres_lottery_ticket
python -m ladder.DAHC.dense.hres_report "$out/raw" --out "$out"
python -m unittest discover -s ladder/tests -p test_hres.py
```

- `Hres_atlas.pdf` 每页显示一个 checkpoint 所有子层的 token 平均 Hres，按 TPP 从大到小排版。`Hres_atlas.md` 按相同顺序引用高清 PNG，行是源流，列是目标流，统一色标为 0–1。
- `raw/*.json` 保存样本偏移与哈希、模型与脚本哈希、每个子层的 H_res 均值和主导源联合直方图。第 j 列的主导源是编码的第 j 个 n 进制数位，最低位对应第 0 列。并列最大时选择最小编号，`tie_fraction` 单列报告存在并列的 token 比例。
- `sites.csv` 与 `summary.csv` 分别按子层、checkpoint 汇总。按目标列取主导源的众数，来源互异且全列一致率下界 ≥ 0.90 记作 shared。再要求平均 H_res 每列最大值的均值 ≥ 0.90 记作 near。无合法众数置换时 agreement_low 仅指全列匹配众数向量的下界，agreement_exact 留空。`figures/overview.png` 展示全部预算，`overview_tpp*.png` 分预算展示。所有非灰色格子的众数都构成置换，橙色和青色满足共享条件，青色还满足锐度条件。单模型详情见 `*_maps.png` 与 `*_depth.png`。
- 逐 token 先判断主导源互异、各列最大值的均值 ≥ 0.90。满足条件的 token 占全体的比例为 token_sharp90。再要求同一子层共用同一个置换，覆盖率最高的置换占全部 token 的比例为 token_fixed90。两者见 `figures/tokens_tpp*.png`。这两个阈值在采集时生效，调整时需要重新采集。

后续的冻结替换、逐子层扫描和固定置换训练见 [Hres lottery ticket 实验](../ticket/README.md)。
