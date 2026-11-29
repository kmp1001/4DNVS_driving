# Stage 9：两阶段 Gaussian 补全 Pipeline（2026-11-29）

## 0. 结论
- **完整 Pipeline 能跑通**：学生输入 → 阶段 1 support → 阶段 2 稀疏 Flow Matching 生成 offset(3) + PCA-16 → Gaussian → 渲染和指标。
  两阶段训练的单卡、2 卡 DDP、渲染步、从 `latest.pt` 续训都跑过。
- **质量没有任何结论**：smoke checkpoint 只训练了 60–120 步。
- **没有提交正式训练**。建议预算：两阶段各 4 GPU × 20000 步，并行约 7.5–9 小时，约 54–65 A6000 GPU 小时（第 7 节），等你批准。
- 过程中发现并修复 2 个 bug（第 5 节），其中一个是 LiDAR free 标签体积的错误，40 个场景已重建。
- **违反了一条约束**：任务要求 smoke 作业不抢占别人，但我的作业启动时刻有 scavenger 分区作业被 Slurm 抢占（第 8 节）。

## 1. 端到端能跑什么
| 部分 | 脚本 | 状态 |
|---|---|---|
| LiDAR free 标签（只用于阶段 1 监督） | `geo.py`、`geo_cache.sbatch` → `cache/lidar_empty/`（32 train + 8 val） | 修复后重建完成 |
| 阶段 1 Surface Support Completion（确定性） | `pipeline.py`，`train_pipeline.py --stage geo` | 单卡 / DDP / 续训通过 |
| 阶段 2 Sparse Feature Diffusion | `sparse_dit.py`、`pipeline.py`，`train_pipeline.py --stage feat` | 单卡 / DDP / 渲染步 / 续训通过 |
| 整条推理 + 评价（val） | `eval_pipeline.py --geo --feat` | nus_0315 第 3 个 chunk 通过 |
| 正式训练脚本（**未提交**） | `train_pipeline.sbatch` | 只做了 `bash -n` 和 `sbatch --test-only` |

没有跑过的路径：`eval_pipeline.py` 的 `--all-chunks`、`--shard`、不带 `--geo`（Teacher support）或不带 `--feat` 的模式。
训练过程中**没有周期性 val 评价**，只存 checkpoint，需要事后用 `eval_pipeline.py` 评。
旧脚本 `geo_labels.py` / `geo_labels2.py` 用的是旧 `geo.py` 签名，现在不能直接运行。

## 2. 从参考文献 / 源码复用了什么
TRELLIS 源码在 `$B/repos/trellis_ref/TRELLIS`（commit 193e050，MIT），论文文本在 `repos/trellis_ref/papers/`。

**TRELLIS（2412.01506）——复用的是公式和配置值，网络是用 torch 自己写的：**
- 扩散过程和速度目标（`trainers/flow_matching/flow_matching.py` 的 `diffuse` / `get_v`），按本项目时间方向改写（我们 t=0 噪声、t=1 数据，TRELLIS t = 1 − t）。
- `sigma_min = 1e-5`、logit-normal(1, 1) 时间采样、AdamW lr 1e-4 / weight decay 0（`configs/generation/slat_flow_img_dit_L_64l8p2_fp16.json`）。
- Euler 采样器形式（`pipelines/samplers/flow_euler.py`）。步数 25 是主会话选的；论文正文写的是 50 步 + CFG 3。
- “只在活动 voxel 上做移位窗口注意力”：在 `sparse_dit.py` 里用 torch SDPA 重写，权重结构就是本项目 V2 的 DiT（20.7M 参数，只多一个零初始化的 support 输入通道）。
- **没有用**：TRELLIS 网络本身（需要 spconv / flash-attn，环境里没装，且没有动静态联合注意力和本项目条件）、CFG、EMA 0.9999、自适应梯度裁剪、timestep rescaling、弹性显存控制。
- 阶段 1 与 TRELLIS 的结构阶段不同：TRELLIS 用 SS-VAE（Dice loss）+ 生成式 flow 产生稀疏结构；我们按你的要求是确定性加权 BCE。

**SPAR3S（2609.03931）：**
- 采用：训练 support = GT ∪ 假阳性噪声的思路（式 (4)）。论文里它用在 scene encoder-decoder 的上采样 occupancy mask 上，不是它的 latent 生成模型上；
  噪声分布论文这一段只写作 “sampled false-positive noise”，我们的“2 voxel 内、数量 U(0,1)×Teacher”是自选的。
- 没用：自回归生成、DDPM token diffusion、focal loss。注意：SPAR3S 把 unobserved 位置**从 loss 中屏蔽**，与你指定的 unknown 弱负监督（0.1）不同。

**GS-Voxel（2608.17988）：** 代码上没有采用任何东西。它同样把“support”和“support 上的属性”分开建模（结构 flow → 几何 flow → 属性 flow，基于 TRELLIS.2，
几何 VAE 用子体素 BCE），对象是已优化的航拍 3DGS，只作为分阶段设计的旁证。

**CompleteSplat（2508.21542）：** 代码和设计上都没有采用。它是单图条件、在 Splatter Image latent 上做 2D 扩散（VAR + latent diffusion，用多视图渲染监督），表示形式与本项目不同。

三篇论文这次搜索没有找到官方代码仓库（只有论文页，CompleteSplat 另有项目页，项目页本身我没有打开核对）：
[SPAR3S](https://arxiv.org/pdf/2609.03931)、[GS-Voxel](https://arxiv.org/pdf/2608.17988)、[CompleteSplat](https://nianticspatial.github.io/completesplat)。

复用的本项目部分：冻结的 G0 / Object Encoder-Decoder、PCA-16、teacher_v2、evidence 缓存、gsplat 渲染和 `evaluate.py` 指标。没有重训、没有重建、没有碰 test。

## 3. 主会话做的设计选择（请逐条检查）
1. **reliable free = 非 teacher-occupied 且（teacher free 或 LiDAR empty r2_K3）**。你没有定义它；这个读法让 LiDAR 进入了训练监督。Teacher occupied 永远是正样本（包括与学生 free 冲突的）。
   每个分支 loss = Σ(w·BCE)/Σw，总和 = static + 1.0 vehicle；阶段 1 不用 teacher confidence。
2. 阶段 1 = 现有稠密 DiT，从 V2 `model_3000.pt` 初始化，确定性：latent 通道在 keep 处放 clean evidence、其余为 0，t = 0，只用 occupancy 头。优化器新建。
3. 阶段 2 = SparseDiT（V2 权重 + 零初始化 support 通道）：只有含 support voxel 的 patch 成为 token。时间方向与公式见第 2 节；Euler 25 步，无 CFG、无 EMA、无 timestep rescaling。
4. 阶段 2 训练 support = keep + teacher occupied + 假阳性（距上述 support 2 voxel 内，数量 U(0,1)×Teacher；走 null path，没有 FM loss，只受渲染约束）。
5. 渲染步（每 4 步 1 次）：t 从同一分布并限制 t > 0.5；L1 + 0.05 LPIPS + 0.1 LiDAR depth，权重 1。
   **V2 的 silhouette loss 和你更早消息里的 Evidence-aware Visibility Loss 没有加入**（最新消息只说用 FM 和 rendering loss）。没有 occupancy 透明度门控。
6. FM loss 按 teacher confidence 加权（1.0 / 0.25），按分支，static + 1.0 vehicle。
7. 两阶段：AdamW 1e-4，warmup 500，clip 1，history / map dropout 0.2，每 GPU batch 1，BF16。

代码里还有这些更细的约定：
- keep voxel 总在 support 里、两阶段都不算 loss；padding 不参与。
- 阶段 2 support 外的输入状态恒为 0；渲染用 clean estimate，offset 限制在 ±0.5 voxel。
- 渲染 loss 的像素 = 域内静态像素 + 车辆 instance mask（腐蚀 1 px），depth 项只在静态像素；每次 2 个目标视图，尽量含 1 个侧/后视未见视图。
- 推理：阶段 1 sigmoid ≥ 0.5 ∪ keep → 阶段 2 采样（评价种子 100）→ 解码器原始透明度。
- LiDAR 标签用场景内所有 chunk 的全部 sweep（含未来帧，只做标签）；射线步长 0.1 m、终点前 0.25 m 截止；静态命中排除车辆/行人框（+0.2 m）；车辆分支在物体坐标系里单独投射。
- DDP 用 `find_unused_parameters=True`。阶段 1 的 velocity 输出不进 loss；另用 CPU 小测试确认此情况下两个 rank 的参数 5 步后差为 0。

## 4. offset / code 替换结果（同一 support，B+occupied；无训练）
来源：`scripts/diag_v2c*.py`，`results/v2_diag3/tables.md`。LPIPS，每格 A（当前可见）/ C（从未见过）：

| 配置 | 过拟合 4 样本均值 | nus_0315（val） |
|---|---|---|
| B（只用真实 evidence） | .438 / .568 | .396 / .600 |
| 生成 offset + 生成 code | .455 / .517 | .508 / .594 |
| Teacher offset + 生成 code | .455 / .516 | .510 / .598 |
| 生成 offset + Teacher code | .420 / .492 | .475 / .550 |
| Teacher offset + Teacher code | .412 / .486 | .472 / .541 |

- 在正确 support 上，**损害主要来自 code**：换 Teacher offset 几乎无变化，换 Teacher code 后过拟合组 A 好于 B。
- 去掉 opacity gate 影响很小（A / C：过拟合组 ≤ .0015；nus_0315 ≤ .003）。
- nus_0315 即使全换 Teacher，A 仍明显差于 B（.472 对 .396）。
- 这些是 V2 的确定性/采样结果，不代表新阶段 2 的质量。

## 5. 本次发现并修复的 bug（记录在 `agent/FIXES.md`）
1. `train_pipeline.py`：日志字段 `render` 与渲染 loss `render` 重名，阶段 2 在第一个渲染步崩溃。日志字段改名 `render_step`。
2. `geo.py`：静态 LiDAR empty 体积没有向外扩 r=2，体积上下边界外的回波不算 “near”，把贴近回波的体素标成 empty。
   修复前与按规则重算相比有 786–4109 个体素不同（每样本 589824 个），大部分为“规则说 near、缓存说 empty”，nus_0315 上集中在边界层。
   修复 = 在扩 2 voxel 的网格上计算后裁剪（车辆分支原本就这样做）。旧缓存改名保留在 `cache/lidar_empty_zclipped/`（修复前的对比在 `results/pipe_smoke/label_check_zclipped.json`）。
   第一次单卡阶段 1 smoke（`pipe_smoke/geo`）用的是旧标签；DDP smoke 用新标签。此前的容差统计 `ray_tolerance.json` 用自己的扩边网格，不受影响。

修复后标签核对（`results/pipe_smoke/label_check.json`）：

| 样本 | 不同体素 | 占比 | 不同处的射线穿过数 | 其中规则判 near |
|---|---|---|---|---|
| nus_0420 c2 | 13 | 0.002% | 2–3 | 0 |
| nus_0804 c3 | 434 | 0.074% | 2–3 | 0 |
| nus_0420 c3 | 153 | 0.026% | 基本 2–3 | 0 |
| nus_0120 c1 | 18 | 0.003% | 2–3 | 0 |
| nus_0315 c2 | 342 | 0.058% | 2–3 | 0 |

（“2–3”是 10%–90% 分位。差异都在阈值 3 附近，符合射线分块/起点不同带来的采样差异。）

## 6. Smoke 结果（全部 RTX A6000，实测）
| 运行 | 步数 | 步时 s（均值 / 中位） | 其中数据组装 s | 峰值显存 GB | loss（前段 → 末段均值） |
|---|---|---|---|---|---|
| 阶段 1，1 卡，4 场景（第 21–120 步） | 120 | 1.02 / 0.91 | 0.50 / 0.39 | 11.9 | support static .88→.26，object 1.53→.32 |
| 阶段 2，1 卡，4 场景，非渲染步 | 120 | 0.94 / 0.86 | 0.51 / 0.39 | 8.0 | fm static 1.68→1.13，object 1.56→1.23 |
| 阶段 2，同上，渲染步 | （25 次） | 1.58 / 1.49 | 1.09 / 0.93 | 8.0 | render .191→.128 |
| 阶段 1，2 卡 DDP，32 场景（第 11–60 步） | 60 | 1.07 / 0.96 | 0.40 / 0.30 | 16.5 | support static 1.01→.29，object 1.76→.55 |
| 阶段 2，2 卡 DDP，32 场景，全部步 | 60 | 1.30 / 1.00 | 0.59 / 0.40 | 13.0 | fm static 1.78→1.49，object 2.54→1.54，render .19→.15 |
| 　其中非渲染 / 渲染步 | | 1.01 / 0.88；2.15 / 2.25 | | | |

- 32 场景（152 个 scene-chunk 对）加载 5–16 s，占显存约 5.6 GB；2 卡作业主机内存峰值约 23 GB。
- 续训：两阶段都从 120 步的 `latest.pt` 续到 124 步，正常。
- DDP 期间忙时 GPU 利用率均值约 50% / 56%；数据组装（单线程、在 GPU 上）约占步时 40%。
- 阶段 2 训练 support 中位约 8.9 万 voxel，最大 19.4 万（smoke 范围内）。

整条推理（`pipe_smoke/eval`，nus_0315 c2，120 步 checkpoint，**只用来证明能跑通、数值有限、图片写出**）：
- 阶段 1 生成 static 34,918 + 车辆 7,210 个 voxel（Teacher 非 keep occupied 84,199 + 2,278），**没有出现“几乎全部预测为占据”**。
- Gaussian：B 38 万 / pipeline 105 万 / Teacher 158 万；推理峰值显存 1.8 GB；阶段 1 0.26 s，阶段 2 采样 25 步 1.8 s。

| LPIPS | all | A | C | vehicle |
|---|---|---|---|---|
| B | .593 | .396 | .600 | .645 |
| pipeline（欠训练） | .618 | .492 | .598 | .601 |
| Teacher | .537 | .559 | .523 | .488 |

图：`results/pipe_smoke/eval/nus_0315_c2_views.png`（行 = B、Teacher、pipeline、GT）。pipeline 行目前是模糊的噪点状 Gaussian。

GPU 用量：smoke 约 **0.23** A6000 GPU 小时（作业 8644431 / 8644482 / 8644570 / 8644597）；重建标签缓存另用 **0.33** GPU 小时（8644520）。

## 7. 完整系统训练预算（未提交）
### 步数建议及依据
两阶段**各 4 GPU × 20000 步**（global batch 4），32 场景、152 个 scene-chunk 对，每步随机域。
- 每阶段 80,000 个样本 = **每个 scene-chunk 对约 526 次**（每次域随机）。
- 参照：V2 过拟合是每个固定样本 1500 次且 loss 仍在降；原 Stage-9 正式计划是 2 卡 × 10000 步 = 20,000 样本（每对约 131 次），本建议是它的 4 倍。
- 远小于文献：TRELLIS 配置 `max_steps = 1,000,000`（每 GPU batch 8），论文 XL 模型 400K 步 × batch 256 ≈ 1 亿样本，本建议约为其 1/1300；SPAR3S latent 模型 1.6M 步 × batch 4。
- **没有任何实测能说明 20000 步够收敛或能泛化**（只有 32 个场景）。建议看 `model_5000 / 10000 / 20000` 的 val 结果再决定。
  若减半到 10000 步，下面时间和 GPU 小时减半。

### 时间与资源
| 阶段 | 步时（实测，2 卡 A6000） | 4 卡墙钟 | A6000 GPU 小时 |
|---|---|---|---|
| 1（geo） | 1.1 s | 6.1 h | 24.4 |
| 2（feat，含 1/4 渲染步） | 1.32 s | 7.3 h | 29.3 |
| 合计（两阶段并行，8 GPU） | | **约 7.5 h** | **约 54** |

- 实测：A6000 的 1 卡和 2 卡步时（只有 60–120 步，含冷缓存读取）。
- 外推：4 卡扩展性（没测；留 +20% 则约 9 h、65 GPU h）；A5000 按慢 1.2–1.4 倍估计 ≈ 9–10 h、65–75 GPU h；L40S **没测**，暂按与 A6000 相同估计。
- 评价（外推）：单卡单 chunk 的评价作业含加载 26 s；8 个 val 场景全部 chunk、每个 checkpoint 约 10 分钟单卡。
- 显存：峰值已分配 16.5 GB（阶段 1）/ 13.0 GB（阶段 2），nvidia-smi 约 18 GB；A5000 24 GB 在 smoke 范围内够用，但长训练的最大值没有保证（旧正式训练含渲染到过 19.95 GB）。
- 磁盘：模型 83 MB，`latest.pt` 249 MB，每 1000 步存一次 → 每阶段约 1.9 GB，**合计约 3.8 GB**。gamma 盘剩 86 GB（已用 98%）。

### 命令（批准后运行；在 `stage9/scripts/`）
```bash
sbatch --job-name=s9-geo  train_pipeline.sbatch geo  20000
sbatch --job-name=s9-feat train_pipeline.sbatch feat 20000
# 默认 4×RTX A6000；换卡型加 --gres=gpu:rtxa5000:4 或 --gres=gpu:l40s:4
sbatch --job-name=s9-geo --gres=gpu:rtxa5000:4 train_pipeline.sbatch geo 20000
```
注意：A6000 节点只有 4 卡 / 16 核，这个默认配置要占整节点。`--test-only` 对三种卡都接受，但预计开始时间约 4 小时后，
且 A6000 和 L40S 的试排结果会抢占 scavenger 作业。

## 8. 约束违反：抢占
任务要求 smoke 测试“从不抢占”。我按节点空闲 GPU 提交到 `gamma` 分区，但 Slurm 仍在我的作业启动时刻抢占了 scavenger 分区的作业
（很可能因为空闲 CPU / 指定节点资源不够）。按时间对应：8184503（11:58:09，对应 8644431 启动）、8172398（12:02:35，对应 8644520）、
8489017 和 8172399（12:08:31，对应 8644570）、8628446（12:13:23，对应 8644597）。这是按时间吻合推断的；这些作业属于其他用户，
查询时都已回到排队状态（PENDING）。我没有手动取消任何别人或你自己的其他作业。发现后没有再提交 GPU 作业。

## 9. 已知风险
1. **Support loss 类别权重**：32 场景 smoke 中 static 的负:正权重约 5.6 : 1（车辆约 2.2 : 1），计数比约 12 : 1。可能偏向少预测；0.5 阈值没有调过也没有按要求搜索。
2. **Teacher 与 LiDAR 几何不一致**（过拟合 4 样本）：20 m 内 teacher 多视角深度只有约 33–48% 像素与相机 LiDAR 深度相差 max(0.25 m, 5%) 以内。
   r2_K3 下 teacher occupied 81% 靠近回波、17% LiDAR-empty（仍作正样本）；teacher unknown 39 / 26 / 35%（靠近 / empty / 未到达），其中 26% 成为权重 1 的负样本；teacher free 77% empty。
3. **阶段 2 在 teacher support 上训练**，随机假阳性不能模拟阶段 1 的系统性漏检和错检；推理时分布差异没有被验证。
4. **V2 初始化来自 4 样本过拟合**（正式 step-1000 权重再训 3000 步），对新场景的影响未知。
5. 替换实验说明 code 误差是主要损害来源；新阶段 2 能否把 code 学好没有任何证据。没有可见性类损失，V2 出现过的“新增 Gaussian 破坏当前可见区域”仍可能出现。
6. 训练中无 val、无 EMA；数据组装占步时约 40%、GPU 利用率约一半。没有做 `torch.compile`（稀疏 token 数每步不同，效果和风险都没测）。
7. gamma 盘 98% 满。

## 10. 需要你决定
1. 是否批准第 7 节预算：步数、卡型、卡数。
2. reliable free 的定义（是否让 LiDAR 进入监督）。
3. 渲染 loss 是否保持现状（不含 silhouette 和 Evidence-aware Visibility Loss）。
4. 两阶段是否都用 V2 权重初始化。
5. 阶段 2 假阳性 support 的做法（半径 2、数量 U(0,1)×Teacher）。
6. 采样与训练细节：25 步、无 CFG、无 EMA。
7. 正式训练前是否先把数据组装改为预取以提速（结果不变的工程改动，本次没做）。
