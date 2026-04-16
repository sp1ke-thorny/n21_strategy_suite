# AGENTS.md

本目录用于比较 `N=21` 条件下多种量子相位估计策略的 `MSE(phi)`、`BMSE` 和 `sqrt(BMSE) / delta_phi` 曲线。当前策略覆盖 single GHZ、固定相位 adaptive GHZ、online feedback、feedback tree、CSS 与 OQI。

这份文档面向后续协作代理，重点记录当前代码约定、接口边界、数据兼容要求，以及自上次生成本文件以来已经发生的主要改动。

## 关键入口

- `n21_strategy_suite/common.py`
  公共数值逻辑入口，包含 GHZ / tree / CSS / OQI / online feedback 的核心计算、BMSE 评估与数据保存。
- `n21_strategy_suite/strategy_*.py`
  各策略独立脚本。一个策略对应一个脚本，负责调用公共函数、生成 `.npz` 数据、打印关键结果。
- `n21_strategy_suite/plot_from_data.py`
  统一从 `data/` 读取 `.npz`，绘制 fig1 / fig2，并额外导出绘图所用 Excel 数据。
- `n21_strategy_suite/data/`
  各策略输出数据目录。`plot_from_data.py` 默认只读这里的数据。

## 建模约定

- 不要随意修改 `compute_scheme(...)`、`compute_tree_scheme(...)`、`compute_css_scheme(...)`、`compute_oqi_scheme(...)` 中的 `MSE/BMSE` 定义。
- 线性 GHZ 策略使用一维 `control_phases`，长度通常与 `measurement_sizes` 相同。
- feedback tree 策略使用扁平化 `tree_control_phases`，长度为 `2**num_steps - 1`。
- CSS 与 OQI 是独立 benchmark，不使用 GHZ 的 `control_phases` 参数化。
- online feedback 策略的 `control_phases_opt` 是在单条代表性在线测量轨迹中按后验反馈逐步生成的，不应视为预先固定的全局优化相位向量。
- online feedback 当前不包含 unwrap / phase unwinding 前缀；它使用与策略标签一致的直接 GHZ schedule。

## 接口与当前行为

- `simulate_feedback_control_phases(...)`
  仅服务于 online feedback 单轨迹模拟。当前会：
  - 在固定 `measurement_sizes` 上顺序生成 `control_phases_opt`
  - 随轨迹返回 `phi_true`、`outcomes`、`phi_estimates`
  - 接收可选的 `phi_true_standard_sample`，供 online 的方差缩减采样使用
- `compute_feedback_average_bmse(...)`
  仅服务于 online feedback 单个 `delta_phi` 的经验 BMSE 估计。当前会：
  - 对 `num_trajectories` 条轨迹取平均
  - 使用高斯分位点分层抽样 `phi_true`
  - 代表性轨迹取分层样本中的中间索引，而不是第一条极端样本
- `compute_feedback_trajectory_bmse_scan(...)`
  仅服务于 online feedback 整条 `delta_phi_scan` 的经验 BMSE 曲线。当前会：
  - 对每个扫描点调用 `compute_feedback_average_bmse(...)`
  - 在相邻 `delta_phi` 点之间复用同一组基础随机数，以降低邻点差分噪声
- `save_strategy_data(...)`
  负责统一保存 `.npz`。当前对 `measurement_sizes` 的约定是：
  - 若全部接近整数，则按整数保存
  - 否则保留浮点值
  这样既兼容传统整数 GHZ schedule，也兼容未来可能的 fractional effective frequency 试验，不影响现有整数策略。

## 数据兼容约定

- `plot_from_data.py` 依赖这些标准字段：
  - `strategy_id`
  - `strategy_label`
  - `measurement_sizes`
  - `control_phases_initial`
  - `control_phases_opt`
  - `delta_phi_target`
  - `phi_plot`
  - `mse_phi`
  - `bmse`
  - `delta_phi_scan`
  - `bmse_scan`
  - `bmse_ratio_scan`
- tree 策略额外依赖：
  - `tree_control_phases_initial`
  - `tree_control_phases_opt`
  - `tree_level_offsets`
- 不要随意改动上述字段名；新增字段应保持向后兼容。
- `plot_from_data.py` 当前会额外导出：
  - `data/plot_data_export.xlsx`
  其中包含 `summary`、`fig1_data`、`fig2_data` 三个工作表。

## 修改约束

- 优先复用 `common.py`，避免在各 `strategy_*.py` 中复制大段公共逻辑。
- 修改 online 策略时，优先只动：
  - `simulate_feedback_control_phases(...)`
  - `compute_feedback_average_bmse(...)`
  - `compute_feedback_trajectory_bmse_scan(...)`
  - `strategy_feedback_online_444222111.py`
  不要把 online 的实验性逻辑扩散到 tree / CSS / OQI / 固定 adaptive 路径。
- 修改绘图逻辑时，优先只动 `plot_from_data.py`，不要在绘图阶段重算物理量。
- 若调整 Monte Carlo 口径，请明确区分：
  - 单条代表性轨迹
  - 单点经验 BMSE
  - 扫描曲线上的经验 BMSE
- 若做展示层平滑，只允许在 `plot_from_data.py` 中进行；不要覆盖原始 `.npz` 数据。

## 最近主要改动

以下内容是相对上次生成本文件后的主要变化，后续修改请在此基础上继续更新。

- 新增并保留了 `plot_from_data.py` 的 Excel 导出逻辑：
  - 输出文件：`data/plot_data_export.xlsx`
  - 工作表：`summary`、`fig1_data`、`fig2_data`
- `strategy_adaptive_444222111.py` 的优化预算已显著提高，当前高预算设置为：
  - `num_points_opt = 401`
  - `n_iterations = 120`
  - `n_restarts = 10`
  这版结果已表明该 fixed-phase adaptive 策略在当前参数化下仍稳定高于 CSS。
- online feedback 试验过 phase unwinding / unwrap 前缀，但该逻辑已全部移除。
  当前 online 路径已恢复为不带解缠前缀的直接 GHZ schedule：
  - `4,4,4,2,2,2,1,1,1`
- online feedback 的 Monte Carlo 采样已改成更稳的方差缩减版本：
  - `phi_true` 采用高斯分位点分层抽样
  - 分位点天然关于 `0` 对称，因此同时实现对称抽样
  - `delta_phi_scan` 相邻点复用同一组基础随机数
- online 相关误差条、CI、展示层平滑等实验性逻辑都已移除；当前主图默认只画保存下来的原始曲线。

## 当前 online 策略状态

- 文件：`strategy_feedback_online_444222111.py`
- 当前 schedule：
  - `MEASUREMENT_SIZES = [4,4,4,2,2,2,1,1,1]`
- 当前扫描设置：
  - `DELTA_PHI_SCAN = np.linspace(1e-3, 5.0, 201)`
- 当前 Monte Carlo 预算：
  - `NUM_TRAJECTORIES = 1000`
- 当前 fig1 口径：
  - 用代表性 online 轨迹生成的 `control_phases_opt`
  - 再通过 `compute_scheme(...)` 计算兼容的 surrogate `MSE(phi)` 曲线
- 当前 fig2 口径：
  - 对每个 `delta_phi` 运行 online Monte Carlo 平均，得到经验 `bmse_scan`

## 最低验证要求

- 修改公共逻辑后，至少运行 `py_compile` 检查受影响文件。
- 修改策略脚本后，确认对应 `.npz` 可以正常生成，且 `plot_from_data.py` 仍可读取。
- 若修改 online 采样逻辑，至少检查：
  - `bmse_scan` 与 `bmse_ratio_scan` 不含 `NaN/Inf`
  - 代表性轨迹的 `control_phases_opt` 长度与 `measurement_sizes` 一致
  - 相邻 `delta_phi` 点的趋势变化符合当前采样口径预期

## 最近修改记录

- `2026-04-16`
  - 移除了 online phase unwinding / unwrap 逻辑，恢复直接 GHZ schedule。
  - 在 online Monte Carlo 中加入了：
    - `phi_true` 分层高斯分位点抽样
    - 对称抽样
    - 相邻 `delta_phi` 的共同随机数
  - 更新本文件以反映当前在线策略、数据导出和接口约定。
