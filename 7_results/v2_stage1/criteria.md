# Stage 1 判据（在看到任何结果之前写下；全部是 agent 自行选定，非用户指定）

样本集：门槛判定用 4 个过拟合样本（results/sanity_final/overfit_samples.json）——任务书验收参考值
.523 / .438(.448) / .568 来自 REPORT_E.md 3.1 节的这一组。4 个验证样本一并报告。

进入 Stage 2 的条件（F3 对比 B，同体素排除规则，逐样本 target 均值后对样本取均值，LPIPS）：
1. “明显改善缺失区域”：过拟合组未观测区域 C 的 LPIPS(F3) <= LPIPS(B) - 0.020（等于验收表要求的改善幅度）。
2. “不严重破坏当前可见区域”：过拟合组 A 的 LPIPS(F3) <= LPIPS(B) + 0.010（等于验收表允许的 .438 -> .448）。
3. 验证组不得反向：验证组 C 的 LPIPS(F3) < LPIPS(B)。否则视为结果含混，停止。
任一不满足 -> 停止，不做 Stage 2 / 3。固定 0.25 m 规则只作报告对照，不参与判定。

free-space 软 / 硬的判定（Stage 2 用）：若任一分支（静态或车辆，过拟合组与验证组合并统计）中，高置信 Teacher
occupied 且非 keep 的体素有超过 5% 落在可靠 student free 内 -> “大量误删”，退回软约束。

可靠 student free（只用学生前视观测：当前 chunk + 之前 chunk；visibility_votes，体素中心，
深度 margin tau = max(0.25 m, 0.05 D)）：
- 静态：看穿视图（z < D - tau - 0.125 m）>= 3 且 落在表面上的视图 = 0 且 非 keep。
- 车辆（物体坐标系，按每个视图时刻的位姿）：看穿视图（z < D - tau - 0.25 m）>= 5 且 表面视图 = 0 且 非 keep、非 padding。
