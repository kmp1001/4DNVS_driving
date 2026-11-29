# Stage 9 实现说明（审阅用）

状态：代码已写完，功能检查进行中，**正式训练未启动**。第 7 节是需要你逐条确认的实现选择，第 8 节是已发现的问题。

## 1. 数据流

```
S1 缓存 (DINO-0, Frame-4/Global-11, 深度, 静态掩码)  +  nuScenes (相机, 框, 地图, LiDAR)
  │
  ├─ build.py evidence   → 证据库：只用 mono（前视）组，逐 chunk 的 G0 token，不跨 chunk 合并   (学生输入)
  ├─ build.py teacher    → 全局教师：front + back 组全部 chunk，一场景一份静态 + 每车一份       (只作标签/损失)
  ├─ scenario.py         → HD map BEV 栅格                                                     (学生输入)
  └─ build.py norm       → 训练场景教师 token 的 [offset/0.25, PCA16] 均值/标准差
  │
dataset.assemble(scene, chunk)  → 一个样本：静态 domain + 进入 domain 的车辆，条件、标签、渲染目标
  │
flow.forward_losses  → 加噪 → dit.HierarchicalDiT → L_FM + L_occ + (每 4 步) L_render
flow.sample          → 纯噪声 Euler 采样 → 占据阈值 → G0 解码头 / Object Decoder → gsplat
```

固定表示（不训练）：DGGT F3 特征、S1 尺度、真实 K 和位姿、G0 编码器（stage 7 R3）、0.25 m 体素、PCA-16、G0 静态高斯头、Object Decoder（**未验收**）。

## 2. 张量形状

| 项 | 静态 | 车辆 |
|---|---|---|
| 网格 | [B, 64, 64, 16]（16×16×4 m，仅 benchmark 用的初始值） | 参考框 + 0.5 m，补成偶数，逐车不同 |
| 生成变量 | 19 = offset 3 + PCA 16 | 19 |
| 条件通道 | 69 | 80 |
| patch 输入 | 8×(19+69)=704 → 256 | 8×(19+80)=792 → 256 |
| fine token | 32×32×8 = 8192 | 例：24×12×10 体素 → 360 |
| global token | 8×8×2 = 128（2 m 单元） | 4×4×4 patch 一个单元 |
| 局部注意力 | 16×16×8 patch 窗口（8×8×4 m）：常规 4 个，平移层 9 个（边界较小，不绕回） | 整车一个序列 |
| 输出 | 占据 logit [B,64,64,16]，速度 [B,64,64,16,19] | 同结构 |

DiT 参数量 20,715,936；宽 256，8 头，8 层，FFN×4。

**静态条件 69 维**：当前证据 27（PCA 码归一化 16、offset/0.25 3、presence 1、状态 3 = 有 token / 自由 / 未知、置信度 1、距离/50 1、log1p(点数)/8 1、自由视图占比 1）；历史证据 28（同上 + 时间差/10 s）；地图 10（可行驶、车道、车道分隔线、道路分隔线、道路边界、人行横道、车道方向 x/y、相对高度、有效位）；动态占用 2（车辆框、行人框覆盖该体素的关键帧比例）；可用标志 2（历史、地图）。

**车辆条件 80 维**：当前 27；历史 28；局部坐标 8（米/5 3、按框尺寸归一化 3、是否在框内 1、是否非补齐体素 1）；车辆向量 16（类别 one-hot 8、尺寸/10 3、相对 ego 位置/20 3、yaw sin/cos 2）；历史标志 1。轨迹：每关键帧 [位置/20, sin, cos, 时间/5] → MLP → 时间平均，加到车辆 global token。

## 3. 数据来源与教师

- **划分**：stage 6 的 `splits_v2.json`，32 训练 / 8 验证 / test 不用（代码里 `scene_names` 断言只允许 train/val）。
- **证据库**（`evidence.build_bank`）：每个 chunk 用 mono 组 8 张前视图；静态点 stride-4，车辆点 stride-1、物体坐标系。token 字段：chunk、体素索引、PCA 码、offset、anchor、点数、本 chunk 内一致/违反视图数、观测距离、方向、时间。
- **历史检索**（`evidence.retrieve`）：当前 chunk 之前的全部 chunk；domain 外扩 1 体素；剔除无效；剔除被当前观测看穿的（front ≥1 且 front > surface，阈值 max(0.25 m, 0.05d)）；每体素按「当前视图一致性 → 自身一致性 → log2 点数 → 距离（5 m 分档，近优先）→ 时间近」取一个。
- **全局教师**（`teacher.build_teacher`）：候选 = (体素, chunk×相机组)；可见性票来自**其他组**的视图；剔除冲突候选；每体素取最优组（一致性 → 距离 → 点数），**不跨组平均点**；选中的点过冻结 G0（分块 + 2.25 m 边带）和 PCA。车辆在物体坐标系做同样处理，重投影时按各视图时刻的框位姿变到世界系。per-chunk 教师 = 同一函数只给一个 chunk。
- **标签**：占据 = 教师 token；静态自由 = 体素中心被 ≥3 个视图看穿、从未落在表面上、且 LiDAR 累积点云里该体素无点；车辆自由 = 前两条；其余未知。前/后相机组在 DGGT 里是**分开编码**的，没有做过 240 张图的联合前向。LiDAR 和非前视相机只进教师、监督和评估。

## 4. 动态物体

归属（`s9.ownership`）= 实例掩码（框投影近者优先 ∧ SegFormer car/truck/bus/train）∧ 深度点在框 +0.5 m 内。一车一份 canonical 物体网格（含静止车），车辆像素不进静态分支。domain 内任一关键帧框触及的车都生成，**没有证据的也保留**。渲染时按目标图像曝光时刻的框位姿摆放。

## 5. Flow Matching 与损失（`flow.py`）

| 体素类别 | y_t | 速度目标 | 占据目标 |
|---|---|---|---|
| 占据 | (1−t)ε + t·y1 | y1 − ε | 1 |
| 可靠自由 | (1−t)ε | −ε（null = 归一化空间的 0） | 0 |
| 未知（含车辆补齐体素） | 新噪声 ε（与 t 无关） | 不监督 | 不监督 |

- 静态与车辆共用同一个 t。t 总体 U(0,1)：渲染步（每 4 步）取 U(0.5,1)，其余步按 2/3 : 1/3 取 U(0,0.5) : U(0.5,1)，混合后仍严格均匀。
- L = L_FM + 1.0·L_occ + λ_r·L_render。L_FM = 0.5×(占据体素均值 + 自由体素均值)；L_occ = 同样分类平衡的 BCE。
- L_render：ŷ1 = y_t + (1−t)v → offset 截到 ±0.5 体素 → PCA 解码 → 解码头（fp32，梯度回传）；透明度 × sigmoid(占据)；L1 + 0.05 LPIPS + 0.1 LiDAR 相对深度。监督像素 = 多视图深度点落在 domain 内的静态像素 ∪ 生成车辆的归属像素（目标深度只用于掩码）。domain 外用**学生真实证据**解码的固定高斯作上下文。
- 条件 dropout：历史、HD map 各自 20%；整块通道置零 + 可用标志置 0。当前证据和物体布局永远保留。
- 采样：Euler 50 步，全场景同步；t=1 再前向一次算占据；阈值在验证集按 F1 选一次后固定。

## 6. 脚本与运行顺序

```
cd stage9/scripts            # 先 source ../../scripts/env.sh
python scenario.py <scenes>                          # CPU，40 个场景已建
python build.py evidence <scenes>                    # GPU
python build.py teacher <scenes>                     # GPU
python build.py norm                                 # 需要全部 32 个训练场景
python checks.py bench <scene> ; python train_flow.py --overfit 4 ... ; python checks.py sanity ...
torchrun --nproc_per_node 2 train_flow.py --out ... --lambda-render λ --batch B     # 正式训练（未启动）
python evaluate.py threshold|main|rollout --ckpt ...
```

## 7. 需要你确认的实现选择（原文没有指定，我定的）

**证据与归属**
1. 静态点 = stride-4 ∧ 缓存的非天空 & dynamic<0.5 ∧ 归属判为静态。行人、骑行者、无框认领的车辆/两轮车像素两边都不用。**摩托车、自行车、行人不进静态也不进物体分支。**
2. 一个视图对某车至少要有 20 个归属的 stride-4 点才使用。
3. 检索排序键和 5 m / log2 分档（第 3 节）；外扩 1 体素的历史 token 只参与筛选，**不输入网络**（网络只看对齐网格）。
4. 条件里的“自由”状态 = 无 token 且看穿票 ≥1 且多于表面票；“有 token”状态位与 presence 通道数值相同（冗余一维）。

**场景与 domain**
5. HD map 直接解析 nuScenes expansion JSON（MapNVS 用的是 py123d 对同一源图层的转换）；**lane_connector 只有占位矩形多边形，已排除**，路口由可行驶区域表示；道路边界 = 可行驶区域减去 3×3 腐蚀；方向来自官方 arcline。
6. domain 中心：50% 当前静态 token 附近 ±4 m，25% 仅历史体素，25% ego 前向 U(−8,32) m、侧向 U(±16) m；xy 对齐 2 m；底面 = 相机高度 −1.5 m −0.5 m。评估固定为 ego 前方 4 m。
7. 车辆纳入条件只看 xy 平面是否触及 domain。

**模型**
8. 位置编码：10 个频率的 Fourier（静态 = ego 相对 + domain 内位置）；AdaLN-Zero 作用于 4 个子层，global→fine 线性层零初始化。
9. 平移窗口只在 x、y 平移半窗，z 不平移。车辆网格补成偶数体素，每个 patch 至少含一个真实体素，所以没有整 patch 的 padding token（补齐体素用有效位通道标出，不监督）。
10. DiT 用 BF16，解码头和渲染 fp32。未用 torch.compile（车辆网格尺寸逐样本变化，会反复重编译）。

**训练与损失**
11. 第 5 节的 t 分层、FM 类别平衡、offset 截断。
12. 归一化统计：静态与车辆教师 token 合并计算。
13. 渲染步每样本 2 个目标视图（当前 chunk 关键帧、6 相机随机、负责像素 ≥2000）；上下文 = chunk ≤ k 的真实证据、domain 外 30 m 内、每体素取最新（**不做冲突过滤**），加上未生成车辆。
14. HD map dropout 连相对高度和有效位一起置零。
15. AdamW lr 1e-4、weight decay 0、fused，warmup 500，clip 1，无 EMA，DDP `find_unused_parameters=True`（有的样本没有车）。batch size 和 λ_r 看 benchmark 后定。

**推理与评估**
16. 保守证据保留（默认关）：当前 token 一致视图 ≥3 且无违反，采样结束后覆盖。
17. Generated Memory rollout：无真实证据的旧生成体素在采样中固定在其路径上（inpainting 式）；有真实证据的体素不读记忆。
18. 评估区域 A/B/C 由多视图深度点对当前/历史学生视图的可见性划分。

## 8. 已发现的问题和限制

1. **未知体素的噪声可能泄露监督掩码**。按补充指令，未知体素在任意 t 都是单位方差噪声；t 接近 1 时它和占据/自由体素统计上可分，网络能从输入推出“哪些位置不监督”，推理时这些位置没有这种状态（训练/推理不一致）。渲染步里这些位置解码的是噪声状态。我按原文实现，**请决定是否保持**。
2. **DGGT 深度跨视图不一致，教师冲突剔除很多**。nus_0315 全局教师 59% 候选组被判冲突，58% 体素全部冲突。对稀疏 LiDAR：front 组深度比中位 0.98 / 0.94 / 0.85（<15 / 15–30 / >30 m），误差 5% 内像素 41% / 40% / 15%；**back 组中位 0.84 / 0.87 / 0.78**（stage 6 已知的后广角相机尺度问题）。同一视图自投影一致率 100%，说明几何代码本身没错。阈值按指令未调。
3. **远车拿不到归属点**：nus_0315 mono 里 30 m 以外车辆掩码内预测深度明显近于框，点落在框外。原因未用 LiDAR 核对。
4. Object Decoder 未验收（`objdec/REPORT.md`），缓存里的车辆码和车辆渲染都是暂定的；在动态表示定下来前不批量建缓存。
5. 4 m 高度截断高建筑；domain 有限，不能当作全场景重建。
6. 跨 chunk 一致性没有训练目标，只有推理级 rollout 检查。

## 9. 功能检查结果与资源

（流水线跑完后填写。）
