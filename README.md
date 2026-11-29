# Stage 9 训练代码审阅目录

这里全部是**指向实际代码的链接**：看到的就是运行的版本；在这里编辑会直接改原文件（`3_dependencies`、`4_upstream_inputs` 是前面阶段的代码，改动会影响旧实验）。
先读 [00_IMPLEMENTATION_STAGE9.md](00_IMPLEMENTATION_STAGE9.md)（数据流、张量形状、我定的实现选择、已知问题）。

## 阅读顺序

### 1_data（数据与监督）
| 文件 | 内容 | 重点核对 |
|---|---|---|
| [s9.py](1_data/s9.py) | 坐标、归属、冻结 G0 编码任意点集、可见性判定 | `ownership`、`encode_points`、`visibility_votes`、`tau` |
| [scenario.py](1_data/scenario.py) | HD map → BEV 栅格（CPU） | 图层、坐标变换 |
| [evidence.py](1_data/evidence.py) | 证据库、历史检索、条件网格、Generated Memory | `view_points`、`retrieve`、`evidence_grid` |
| [teacher.py](1_data/teacher.py) | 全局 / per-chunk 多视图教师与标签 | `select`、`build_teacher` 的自由空间 |
| [dataset.py](1_data/dataset.py) | domain 选择、地图/框/物体条件、渲染目标、上下文、归一化 | `assemble`、`choose_domain`、`object_sample`、`render_target`、`context_tokens` |
| [build.py](1_data/build.py) | 缓存构建命令行 | – |

### 2_model_train（模型与训练）
| 文件 | 内容 | 重点核对 |
|---|---|---|
| [dit.py](2_model_train/dit.py) | Joint Hierarchical 3D DiT | `Block.forward`、`window_index`、`HierarchicalDiT.forward` |
| [flow.py](2_model_train/flow.py) | 条件拼接与 dropout、加噪、损失、渲染监督、采样 | `conditions`、`noisy_state`、`sample_t`、`forward_losses`、`render_loss` |
| [train_flow.py](2_model_train/train_flow.py) | 优化器、采样顺序、验证、checkpoint（原名 train.py，与 DGGT 仓库同名文件冲突后改名） | 超参数 |

### 3_dependencies（训练时实际调用到的旧代码，只需看列出的部分）
文件名前缀是原所在目录。

| 文件 | 用到的定义（行号） |
|---|---|
| [stage8__model.py](3_dependencies/stage8__model.py) | `Scene6` 38–54（场景系），`unpack` 57–58，`build` 66–120（只被等价性检查用到），`SceneAE` 200–246（G0 分支，加载权重） |
| [stage8__codec.py](3_dependencies/stage8__codec.py) | `G0` 权重路径 9，`load_g0` 35–38 |
| [stage5__compact.py](3_dependencies/stage5__compact.py) | `knn` 35–48，`gaussian_params` 158–163 |
| [stage4__ae.py](3_dependencies/stage4__ae.py) | 常量（K_NB、N_GS、RADIUS、VOXEL）36，`mlp` 158–162，`LocalAttention` 165–182，`AE` 185–228（F3 点编码器与高斯头），`render` 231–234（gsplat） |
| [stage3__s3_common.py](3_dependencies/stage3__s3_common.py) | `mat_to_quat` 34–38，`quat_mul` 41–45，`Metrics` 145–179（LPIPS） |
| [stage3__s3_nus.py](3_dependencies/stage3__s3_nus.py) | `NusFull` 12–23，`box_polygon` 53–73，`instance_map` 84–97 |
| [stage3__s3t2_dyn.py](3_dependencies/stage3__s3t2_dyn.py) | `vehicle_mask` 31–34 |
| [stage3__nus_boxes.py](3_dependencies/stage3__nus_boxes.py) | `quat_R` 5–9，`box_at` 22–46（框时间插值） |
| [scripts__dggt_lib.py](3_dependencies/scripts__dggt_lib.py) | `Scene` 30–71（内参缩放、图像读取基类） |
| [nuscenes_devkit__arcline_path_utils.py](3_dependencies/nuscenes_devkit__arcline_path_utils.py) | nuScenes devkit 1.1.11 原文件，只用 `discretize_lane` |

另外用到的外部库：`torch.nn.functional.scaled_dot_product_attention`、`gsplat.rasterization`（1.5.3）、`lpips`（alex）、`cv2.fillPoly / polylines`、`scipy.spatial.cKDTree`。

权重输入（不是代码）：G0 `stage7/results/r3/train/model_10000.pt`，PCA `stage8/results/a/pca.pt`，Object Decoder `objdec/results/train/decoder.pt`（未验收）。

### 4_upstream_inputs（已经跑过、产生训练输入的脚本）
`stage6__prep.py`（场景准备）、`stage6__seg_shard.py`（语义分割）、`stage6__build_cache.py` / `stage6__cache.py` / `stage6__geometry.py`（DGGT 特征缓存与 S1 尺度）、`stage7__train_ae.py` / `stage7__model.py`（G0 训练）、`stage8__pca.py`（PCA）、`objdec__*.py`（Object Decoder）。

### 5_checks_eval（检查与评估，不参与训练）
`checks.py`、`teacher_check.py`、`evaluate.py`、`check_map.py`，以及在单卡分配里跑检查用的 `hold.sbatch`、`run.sh`、`pipeline_checks.sh`。
