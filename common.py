from __future__ import annotations

import itertools
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np


SUITE_DIR = Path(__file__).resolve().parent
DATA_DIR = SUITE_DIR / "data"


def parity_prob(sign, k, phi, control_phase):
    """输入: sign 是奇偶测量结果 (+1 或 -1), k 是 GHZ 块大小,
    phi 是真实相位(标量或数组), control_phase 是测量使用的参考相位。
    作用: 计算奇偶测量模型 p(sign | phi)。
    输出: 返回观测到该 sign 的概率, 并保持 numpy 对 phi/control_phase
    的广播行为。
    """
    return 0.5 * (1.0 + sign * np.cos(k * (phi - control_phase)))


def make_phi_grid(delta_phi_value, num_points, min_span=math.pi):
    """输入: delta_phi_value 是先验宽度, num_points 是网格分辨率,
    min_span 是相位区间的最小半宽。
    作用: 构造积分和画图共用的相位网格。
    输出: 返回一维 numpy 数组, 范围为 [-phi_int_max, phi_int_max],
    其中 phi_int_max = max(6 * delta_phi_value, min_span)。
    """
    phi_int_max = max(6.0 * delta_phi_value, min_span)
    return np.linspace(-phi_int_max, phi_int_max, num_points)


def normalized_prior(phi_grid, delta_phi_value):
    """输入: phi_grid 是相位网格, delta_phi_value 是高斯先验宽度。
    作用: 构造所有贝叶斯平均中使用的先验分布。
    输出: 返回在 phi_grid 上经过梯形积分数值归一化的一维先验数组。
    """
    prior = np.exp(-0.5 * (phi_grid / delta_phi_value) ** 2)
    prior /= np.trapz(prior, phi_grid)
    return prior


@lru_cache(maxsize=None)
def build_branch_signs(num_steps):
    """输入: num_steps 是测量轮数。
    作用: 枚举多步策略下所有完整的 +/-1 测量结果分支。
    输出: 返回 shape 为 (2**num_steps, num_steps) 的数组, 每一行是一条
    完整测量分支。
    """
    return np.array(list(itertools.product((1.0, -1.0), repeat=num_steps)), dtype=float)


def compute_branch_probabilities(branch_signs, measurement_sizes, control_phases, phi_grid):
    """输入: branch_signs 枚举所有完整分支, measurement_sizes 和
    control_phases 定义线性策略, phi_grid 是相位网格。
    作用: 计算线性“每层一个 control phase”模型下的条件概率
    p(branch | phi)。
    输出: 返回 shape 为 (num_branches, num_phi) 的概率矩阵。
    """
    branch_probabilities = np.ones((branch_signs.shape[0], phi_grid.size))

    for step_index, (size, control_phase) in enumerate(zip(measurement_sizes, control_phases)):
        step_signs = branch_signs[:, step_index][:, None]
        step_probability = parity_prob(step_signs, size, phi_grid[None, :], control_phase)
        branch_probabilities *= step_probability

    return branch_probabilities


def wrap_to_pi(control_phases):
    """输入: control_phases 是任意角度标量或数组。
    作用: 将优化变量限制在标准区间 [-pi, pi) 内。
    输出: 返回包裹到该区间后的角度数组, 广播形状保持不变。
    """
    return (np.asarray(control_phases, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def normalize_density(density, phi_grid):
    """输入: density 是定义在 phi_grid 上的一维非负密度。
    作用: 用梯形积分将其数值归一化为概率分布。
    输出: 返回与 density 同 shape 的归一化密度数组。
    """
    density = np.asarray(density, dtype=float)
    normalization = np.maximum(np.trapz(density, phi_grid), 1e-300)
    return density / normalization


def posterior_mean(density, phi_grid):
    """输入: density 是定义在 phi_grid 上的一维后验密度。
    作用: 计算当前后验对应的贝叶斯估计 phi_est = E[phi]。
    输出: 返回一个标量后验均值。
    """
    normalized_density = normalize_density(density, phi_grid)
    return np.trapz(phi_grid * normalized_density, phi_grid)


def adaptive_feedback_parity_prob(
    sign,
    measurement_size,
    phi,
    control_theta,
    *,
    visibility=0.996,
    detection_fidelity=1.0,
):
    """输入: sign 是二值测量结果 +/-1, measurement_size 是当前 GHZ 块大小,
    phi 是待评估的相位, control_theta 是 MATLAB 方案里的控制角 theta_ctrl,
    visibility / detection_fidelity 给出实验对比度因子。
    作用: 计算 MATLAB 自适应反馈方案使用的单步似然
    0.5 * (1 + sign * v * fd * cos(k * phi - theta_ctrl))。
    输出: 返回与 phi 广播兼容的概率数组。
    """
    contrast = visibility * detection_fidelity
    return 0.5 * (1.0 + sign * contrast * np.cos(measurement_size * phi - control_theta))


def update_posterior_density(
    current_density,
    measurement_size,
    control_theta,
    outcome,
    phi_grid,
    *,
    visibility=0.996,
    detection_fidelity=1.0,
):
    """输入: current_density 是当前后验, measurement_size 是本次 GHZ 块大小,
    control_theta 是 MATLAB 方案里的控制角 theta_ctrl, outcome 是实际测得的 +/-1 结果。
    作用: 按 MATLAB 方案的单步奇偶测量似然更新后验。
    输出: 返回数值归一化后的下一步后验密度。
    """
    likelihood = adaptive_feedback_parity_prob(
        outcome,
        measurement_size,
        phi_grid,
        control_theta,
        visibility=visibility,
        detection_fidelity=detection_fidelity,
    )
    return normalize_density(current_density * likelihood, phi_grid)


def matlab_feedback_control_theta(
    current_density,
    measurement_size,
    phi_grid,
    *,
    visibility=0.996,
    detection_fidelity=1.0,
):
    """输入: current_density 是一次真实测量更新后的当前后验, measurement_size 是刚完成测量的 GHZ 块大小,
    phi_grid 是后验定义所在的相位网格, visibility / detection_fidelity 是实验对比度因子。
    作用: 复现 MATLAB 中基于后验低阶系数的解析相位更新规则, 直接给出下一次测量的 theta_ctrl。
    输出: 返回包裹到 [-pi, pi) 的控制角 theta_ctrl。
    """
    current_density = normalize_density(current_density, phi_grid)
    c1 = np.trapz(current_density * np.exp(1j * measurement_size * phi_grid), phi_grid)
    c2 = np.trapz(current_density * np.exp(1j * 2.0 * measurement_size * phi_grid), phi_grid)

    contrast = visibility * detection_fidelity
    alpha_c = np.angle(c1 ** 2 - (contrast ** 2) * c2)
    e_minus = np.exp(-1j * alpha_c)
    e_plus = np.exp(1j * alpha_c)

    denominator = e_minus - e_plus * (np.conjugate(c2) ** 2)
    if abs(denominator) < 1e-14:
        return float(wrap_to_pi(np.angle(c1)))

    numerator = 2j * np.imag(e_minus * c2) - (1.0 - abs(c2) ** 2)
    theta_candidate = np.angle(np.sqrt(numerator / denominator))

    if not np.isfinite(theta_candidate):
        theta_candidate = np.angle(c1)

    return float(wrap_to_pi(theta_candidate))


def sample_measurement_outcome(
    phi_true,
    measurement_size,
    control_theta,
    rng,
    *,
    visibility=0.996,
    detection_fidelity=1.0,
):
    """输入: phi_true 是本次模拟使用的真实相位, measurement_size 是 GHZ 块大小,
    control_theta 是 MATLAB 方案里的控制角 theta_ctrl, rng 是 numpy 随机数生成器。
    作用: 根据 MATLAB 方案的二值测量模型随机采样一次实际测量结果。
    输出: 返回 +1.0 或 -1.0。
    """
    p_plus = float(
        adaptive_feedback_parity_prob(
            1.0,
            measurement_size,
            phi_true,
            control_theta,
            visibility=visibility,
            detection_fidelity=detection_fidelity,
        )
    )
    return 1.0 if rng.random() < p_plus else -1.0


@lru_cache(maxsize=None)
def _standard_normal_quantiles(num_samples):
    """Return fixed midpoint Gaussian quantiles for variance-reduced sampling."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    normal = NormalDist()
    return np.array(
        [normal.inv_cdf((sample_index + 0.5) / num_samples) for sample_index in range(num_samples)],
        dtype=float,
    )


def _simulate_feedback_control_phases_on_grid(
    measurement_sizes,
    phi_grid,
    prior_density,
    phi_true,
    rng,
    *,
    initial_control_phase=0.0,
):
    """Run one online feedback trajectory on a precomputed grid and prior."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    current_density = np.asarray(prior_density, dtype=float).copy()

    control_phases = np.empty(measurement_sizes.size, dtype=float)
    control_thetas = np.empty(measurement_sizes.size, dtype=float)
    outcomes = np.empty(measurement_sizes.size, dtype=float)
    phi_estimates = np.empty(measurement_sizes.size, dtype=float)

    current_theta = float(wrap_to_pi(measurement_sizes[0] * initial_control_phase))

    for step_index, measurement_size in enumerate(measurement_sizes):
        control_theta = current_theta
        control_phase = float(wrap_to_pi(control_theta / measurement_size))

        outcome = sample_measurement_outcome(
            phi_true,
            measurement_size,
            control_theta,
            rng,
        )
        current_density = update_posterior_density(
            current_density,
            measurement_size,
            control_theta,
            outcome,
            phi_grid,
        )

        control_phases[step_index] = control_phase
        control_thetas[step_index] = control_theta
        outcomes[step_index] = outcome
        phi_estimates[step_index] = posterior_mean(current_density, phi_grid)

        if step_index + 1 < measurement_sizes.size:
            next_measurement_size = measurement_sizes[step_index + 1]
            current_theta = matlab_feedback_control_theta(
                current_density,
                next_measurement_size,
                phi_grid,
            )

    return {
        "phi_true": phi_true,
        "phi_grid": phi_grid,
        "control_phases_opt": control_phases,
        "control_thetas_opt": control_thetas,
        "outcomes": outcomes,
        "phi_estimates": phi_estimates,
        "bmse_trajectory": (phi_true - phi_estimates[-1]) ** 2,
        "posterior_final": current_density,
    }


def simulate_feedback_control_phases(
    measurement_sizes,
    delta_phi_value,
    *,
    num_points,
    random_seed,
    initial_control_phase=0.0,
    phi_true_standard_sample=None,
    min_span=math.pi,
):
    """Simulate one online feedback trajectory using the public compatibility API."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    rng = np.random.default_rng(random_seed)
    phi_grid = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior_density = normalized_prior(phi_grid, delta_phi_value)

    phi_limit = float(np.max(np.abs(phi_grid)))
    if phi_true_standard_sample is None:
        phi_true = float(rng.normal(loc=0.0, scale=delta_phi_value))
        while abs(phi_true) > phi_limit:
            phi_true = float(rng.normal(loc=0.0, scale=delta_phi_value))
    else:
        # Online variance reduction: reuse the same standardized prior sample across nearby delta_phi values.
        phi_true = float(delta_phi_value * phi_true_standard_sample)
        phi_true = float(np.clip(phi_true, -phi_limit, phi_limit))

    return _simulate_feedback_control_phases_on_grid(
        measurement_sizes,
        phi_grid,
        prior_density,
        phi_true,
        rng,
        initial_control_phase=initial_control_phase,
    )


def compute_feedback_average_bmse(
    measurement_sizes,
    delta_phi_value,
    *,
    num_points,
    random_seed,
    initial_control_phase=0.0,
    min_span=math.pi,
    num_trajectories=1,
    use_fixed_phi_nodes=False,
    num_phi_nodes=None,
):
    """Estimate empirical BMSE for one online-feedback prior width."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    num_trajectories = int(num_trajectories)
    if num_trajectories <= 0:
        raise ValueError("num_trajectories must be positive")
    phi_grid = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior_density = normalized_prior(phi_grid, delta_phi_value)
    phi_limit = float(np.max(np.abs(phi_grid)))

    representative_result = None
    bmse_samples = np.empty(num_trajectories, dtype=float)

    if use_fixed_phi_nodes:
        if num_phi_nodes is None:
            raise ValueError("num_phi_nodes must be provided when use_fixed_phi_nodes=True")
        num_phi_nodes = int(num_phi_nodes)
        if num_phi_nodes <= 0:
            raise ValueError("num_phi_nodes must be positive")
        if num_trajectories % num_phi_nodes != 0:
            raise ValueError(
                "num_trajectories must be divisible by num_phi_nodes when use_fixed_phi_nodes=True"
            )

        num_outcome_trajectories = num_trajectories // num_phi_nodes
        representative_node_index = num_phi_nodes // 2
        representative_outcome_index = num_outcome_trajectories // 2
        phi_true_standard_samples = _standard_normal_quantiles(num_phi_nodes)

        for node_index in range(num_phi_nodes):
            # Fixed Gaussian nodes: remove outer phi_true sampling noise while keeping outcome Monte Carlo.
            phi_true = float(delta_phi_value * phi_true_standard_samples[node_index])
            phi_true = float(np.clip(phi_true, -phi_limit, phi_limit))
            for outcome_index in range(num_outcome_trajectories):
                trajectory_index = node_index * num_outcome_trajectories + outcome_index
                trajectory_result = _simulate_feedback_control_phases_on_grid(
                    measurement_sizes,
                    phi_grid,
                    prior_density,
                    phi_true,
                    np.random.default_rng(random_seed + trajectory_index),
                    initial_control_phase=initial_control_phase,
                )
                bmse_samples[trajectory_index] = trajectory_result["bmse_trajectory"]
                if (
                    node_index == representative_node_index
                    and outcome_index == representative_outcome_index
                ):
                    representative_result = trajectory_result
    else:
        representative_index = num_trajectories // 2
        phi_true_standard_samples = _standard_normal_quantiles(num_trajectories)

        for trajectory_index in range(num_trajectories):
            # Online variance reduction: stratified Gaussian quantiles are symmetric about zero,
            # so this gives stratified sampling and antithetic pairs at the same time.
            phi_true = float(delta_phi_value * phi_true_standard_samples[trajectory_index])
            phi_true = float(np.clip(phi_true, -phi_limit, phi_limit))
            trajectory_result = _simulate_feedback_control_phases_on_grid(
                measurement_sizes,
                phi_grid,
                prior_density,
                phi_true,
                np.random.default_rng(random_seed + trajectory_index),
                initial_control_phase=initial_control_phase,
            )
            bmse_samples[trajectory_index] = trajectory_result["bmse_trajectory"]
            if trajectory_index == representative_index:
                representative_result = trajectory_result

    return {
        "bmse": float(np.mean(bmse_samples)),
        "representative_result": representative_result,
        "bmse_samples": bmse_samples,
    }


def _validate_n_jobs(n_jobs):
    n_jobs = int(n_jobs)
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1")
    return n_jobs


def _compute_feedback_scan_point(args):
    (
        scan_index,
        delta_phi_value,
        measurement_sizes,
        num_points,
        random_seed,
        initial_control_phase,
        min_span,
        num_trajectories,
        use_fixed_phi_nodes,
        num_phi_nodes,
    ) = args
    average_result = compute_feedback_average_bmse(
        measurement_sizes,
        delta_phi_value,
        num_points=num_points,
        random_seed=random_seed,
        initial_control_phase=initial_control_phase,
        min_span=min_span,
        num_trajectories=num_trajectories,
        use_fixed_phi_nodes=use_fixed_phi_nodes,
        num_phi_nodes=num_phi_nodes,
    )
    return scan_index, average_result["bmse"]


def compute_feedback_trajectory_bmse_scan(
    measurement_sizes,
    delta_phi_scan,
    *,
    num_points,
    random_seed,
    initial_control_phase=0.0,
    min_span=math.pi,
    num_trajectories=1,
    use_fixed_phi_nodes=False,
    num_phi_nodes=None,
    n_jobs=1,
):
    """Scan online-feedback empirical BMSE over prior widths."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    delta_phi_scan = np.asarray(delta_phi_scan, dtype=float)
    n_jobs = _validate_n_jobs(n_jobs)
    bmse_scan = np.empty_like(delta_phi_scan, dtype=float)

    scan_args = [
        (
            scan_index,
            float(delta_phi_value),
            measurement_sizes,
            num_points,
            random_seed,
            initial_control_phase,
            min_span,
            num_trajectories,
            use_fixed_phi_nodes,
            num_phi_nodes,
        )
        for scan_index, delta_phi_value in enumerate(delta_phi_scan)
    ]

    if n_jobs == 1:
        for scan_args_item in scan_args:
            scan_index, bmse_value = _compute_feedback_scan_point(scan_args_item)
            bmse_scan[scan_index] = bmse_value
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for scan_index, bmse_value in executor.map(_compute_feedback_scan_point, scan_args):
                bmse_scan[scan_index] = bmse_value

    bmse_ratio_scan = np.sqrt(bmse_scan) / delta_phi_scan

    return {
        "bmse_scan": bmse_scan,
        "bmse_ratio_scan": bmse_ratio_scan,
    }


def _tree_level_offsets(num_steps):
    """输入: num_steps 是反馈树的深度。
    作用: 定义 full tree 扁平数组表示中每一层的起始下标。
    输出: 返回一维整数数组 [0, 1, 3, 7, ...], 每层一个 offset。
    """
    return 2 ** np.arange(num_steps, dtype=int) - 1


@lru_cache(maxsize=None)
def _tree_branch_node_indices(num_steps):
    """输入: num_steps 是测量轮数。
    作用: 使用前缀编码规则 +1 -> 0, -1 -> 1, 计算每条完整分支在每一层
    对应访问到的节点编号。
    输出: 返回 shape 为 (num_steps, num_branches) 的整数数组, 每个元素是
    该层内部的 node index。
    """
    branch_signs = build_branch_signs(num_steps)
    num_branches = branch_signs.shape[0]
    branch_node_indices = np.zeros((num_steps, num_branches), dtype=int)

    # 前缀测量结果按二进制编码: +1 -> 0, -1 -> 1。
    prefix_indices = np.zeros(num_branches, dtype=int)
    for step_index in range(1, num_steps):
        prefix_bits = (branch_signs[:, step_index - 1] < 0.0).astype(int)
        prefix_indices = (prefix_indices << 1) | prefix_bits
        branch_node_indices[step_index] = prefix_indices

    return branch_node_indices


@lru_cache(maxsize=None)
def _tree_branch_phase_indices(num_steps):
    """输入: num_steps 是测量轮数。
    作用: 将每层内部的 node index 转换成 tree_control_phases 扁平数组中
    的绝对下标。
    输出: 返回 shape 为 (num_steps, num_branches) 的整数数组, 元素是
    扁平 tree 相位向量中的绝对索引。
    """
    level_offsets = _tree_level_offsets(num_steps)
    return level_offsets[:, None] + _tree_branch_node_indices(num_steps)


def _validate_tree_control_phases(tree_measurement_sizes, tree_control_phases):
    """输入: tree_measurement_sizes 是每层 GHZ 大小数组,
    tree_control_phases 是扁平化后的 full tree 相位向量。
    作用: 统一输入类型, 并检查 tree 相位总数是否满足 2**num_steps - 1。
    输出: 返回 (tree_measurement_sizes, tree_control_phases, level_offsets)
    三元组, 供后续 tree 计算直接使用。
    """
    tree_measurement_sizes = np.asarray(tree_measurement_sizes, dtype=float)
    tree_control_phases = np.asarray(tree_control_phases, dtype=float)

    if tree_measurement_sizes.ndim != 1:
        raise ValueError("tree_measurement_sizes must be a one-dimensional array")

    num_steps = tree_measurement_sizes.size
    expected_num_tree_phases = 2 ** num_steps - 1
    if tree_control_phases.shape != (expected_num_tree_phases,):
        raise ValueError(
            "tree_control_phases must have length 2**num_steps - 1 "
            f"(expected {expected_num_tree_phases}, got {tree_control_phases.size})"
        )

    return tree_measurement_sizes, tree_control_phases, _tree_level_offsets(num_steps)


def compute_scheme(measurement_sizes, control_phases, delta_phi_value, *, num_points, min_span=math.pi):
    """Evaluate a fixed linear phase-control strategy under Bayesian MSE."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    control_phases = np.asarray(control_phases, dtype=float)

    if measurement_sizes.shape != control_phases.shape:
        raise ValueError("measurement_sizes and control_phases must have the same shape")

    phi_plot = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior = normalized_prior(phi_plot, delta_phi_value)
    branch_signs = build_branch_signs(measurement_sizes.size)

    branch_probabilities = compute_branch_probabilities(
        branch_signs,
        measurement_sizes,
        control_phases,
        phi_plot,
    )

    posterior_weight = branch_probabilities * prior[None, :]
    denom = np.trapz(posterior_weight, phi_plot, axis=1)
    numer = np.trapz(phi_plot[None, :] * posterior_weight, phi_plot, axis=1)
    phi_est = numer / np.maximum(denom, 1e-300)

    mse_phi = np.sum(
        branch_probabilities * (phi_plot[None, :] - phi_est[:, None]) ** 2,
        axis=0,
    )
    bmse = np.trapz(prior * mse_phi, phi_plot)

    return {
        "phi_plot": phi_plot,
        "mse_phi": mse_phi,
        "bmse": bmse,
        "phi_est": phi_est,
    }


def compute_tree_scheme(
    tree_measurement_sizes,
    tree_control_phases,
    delta_phi_value,
    *,
    num_points,
    min_span=math.pi,
):
    """Evaluate a fixed full feedback-tree strategy under Bayesian MSE."""
    tree_measurement_sizes, tree_control_phases, level_offsets = _validate_tree_control_phases(
        tree_measurement_sizes,
        tree_control_phases,
    )

    num_steps = tree_measurement_sizes.size
    phi_plot = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior = normalized_prior(phi_plot, delta_phi_value)
    branch_signs = build_branch_signs(num_steps)
    branch_phase_indices = _tree_branch_phase_indices(num_steps)

    branch_probabilities = np.ones((branch_signs.shape[0], phi_plot.size), dtype=float)

    for step_index, size in enumerate(tree_measurement_sizes):
        step_signs = branch_signs[:, step_index][:, None]
        current_control_phases = tree_control_phases[branch_phase_indices[step_index]][:, None]
        step_probability = parity_prob(step_signs, size, phi_plot[None, :], current_control_phases)
        branch_probabilities *= step_probability

    posterior_weight = branch_probabilities * prior[None, :]
    denom = np.trapz(posterior_weight, phi_plot, axis=1)
    numer = np.trapz(phi_plot[None, :] * posterior_weight, phi_plot, axis=1)
    phi_est = numer / np.maximum(denom, 1e-300)

    mse_phi = np.sum(
        branch_probabilities * (phi_plot[None, :] - phi_est[:, None]) ** 2,
        axis=0,
    )
    bmse = np.trapz(prior * mse_phi, phi_plot)

    return {
        "phi_plot": phi_plot,
        "mse_phi": mse_phi,
        "bmse": bmse,
        "phi_est": phi_est,
        "tree_level_offsets": level_offsets,
    }


def bmse_objective(
    measurement_sizes,
    control_phases,
    delta_phi_value,
    *,
    num_points,
    min_span=math.pi,
):
    """Return scalar BMSE for a fixed linear strategy."""
    return compute_scheme(
        measurement_sizes,
        control_phases,
        delta_phi_value,
        num_points=num_points,
        min_span=min_span,
    )["bmse"]


def tree_bmse_objective(
    tree_measurement_sizes,
    tree_control_phases,
    delta_phi_value,
    *,
    num_points,
    min_span=math.pi,
):
    """Return scalar BMSE for a fixed full-tree strategy."""
    return compute_tree_scheme(
        tree_measurement_sizes,
        tree_control_phases,
        delta_phi_value,
        num_points=num_points,
        min_span=min_span,
    )["bmse"]


def finite_difference_gradient(
    measurement_sizes,
    control_phases,
    delta_phi_value,
    *,
    num_points,
    gradient_epsilon,
    min_span=math.pi,
):
    """输入: measurement_sizes 和 control_phases 定义线性策略,
    delta_phi_value 是先验宽度, num_points 定义积分网格,
    gradient_epsilon 是有限差分步长, min_span 控制最小网格半宽。
    作用: 用中心有限差分估计每个线性 control phase 的 dBMSE / dPhi。
    输出: 返回与 control_phases 同 shape 的梯度数组。
    """
    gradient = np.zeros_like(control_phases, dtype=float)

    for idx in range(control_phases.size):
        phases_plus = control_phases.copy()
        phases_minus = control_phases.copy()

        phases_plus[idx] = wrap_to_pi(phases_plus[idx] + gradient_epsilon)
        phases_minus[idx] = wrap_to_pi(phases_minus[idx] - gradient_epsilon)

        bmse_plus = bmse_objective(
            measurement_sizes,
            phases_plus,
            delta_phi_value,
            num_points=num_points,
            min_span=min_span,
        )
        bmse_minus = bmse_objective(
            measurement_sizes,
            phases_minus,
            delta_phi_value,
            num_points=num_points,
            min_span=min_span,
        )
        gradient[idx] = (bmse_plus - bmse_minus) / (2.0 * gradient_epsilon)

    return gradient


def _tree_finite_difference_gradient(
    tree_measurement_sizes,
    tree_control_phases,
    delta_phi_value,
    *,
    num_points,
    gradient_epsilon,
    min_span=math.pi,
):
    """输入: tree_measurement_sizes 和 tree_control_phases 定义 tree 策略,
    delta_phi_value 是先验宽度, num_points 定义积分网格,
    gradient_epsilon 是有限差分步长, min_span 控制最小网格半宽。
    作用: 用中心有限差分估计每个 tree 节点相位的 dBMSE / dPhi_node。
    输出: 返回与 tree_control_phases 同 shape 的梯度数组。
    """
    gradient = np.zeros_like(tree_control_phases, dtype=float)

    for idx in range(tree_control_phases.size):
        phases_plus = tree_control_phases.copy()
        phases_minus = tree_control_phases.copy()

        phases_plus[idx] = wrap_to_pi(phases_plus[idx] + gradient_epsilon)
        phases_minus[idx] = wrap_to_pi(phases_minus[idx] - gradient_epsilon)

        bmse_plus = tree_bmse_objective(
            tree_measurement_sizes,
            phases_plus,
            delta_phi_value,
            num_points=num_points,
            min_span=min_span,
        )
        bmse_minus = tree_bmse_objective(
            tree_measurement_sizes,
            phases_minus,
            delta_phi_value,
            num_points=num_points,
            min_span=min_span,
        )
        gradient[idx] = (bmse_plus - bmse_minus) / (2.0 * gradient_epsilon)

    return gradient


def analytic_gradient(
    measurement_sizes,
    control_phases,
    delta_phi_value,
    *,
    num_points,
    min_span=math.pi,
):
    """Compute the analytic BMSE gradient for a linear strategy."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    control_phases = np.asarray(control_phases, dtype=float)

    if measurement_sizes.shape != control_phases.shape:
        raise ValueError("measurement_sizes and control_phases must have the same shape")

    num_steps = measurement_sizes.size
    phi_grid = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior = normalized_prior(phi_grid, delta_phi_value)
    phi_prior = phi_grid * prior
    branch_signs = build_branch_signs(num_steps)

    num_branches = branch_signs.shape[0]
    num_phi = phi_grid.size

    step_probabilities = np.empty((num_steps, num_branches, num_phi), dtype=float)
    step_probability_derivatives = np.empty_like(step_probabilities)

    for step_index, (size, control_phase) in enumerate(zip(measurement_sizes, control_phases)):
        step_signs = branch_signs[:, step_index][:, None]
        phase_argument = size * (phi_grid[None, :] - control_phase)

        step_probabilities[step_index] = 0.5 * (1.0 + step_signs * np.cos(phase_argument))
        # d/dPhi 0.5 * (1 + sign * cos(k * (phi - Phi))).
        step_probability_derivatives[step_index] = 0.5 * step_signs * size * np.sin(phase_argument)

    prefix_products = np.ones((num_steps + 1, num_branches, num_phi), dtype=float)
    suffix_products = np.ones((num_steps + 1, num_branches, num_phi), dtype=float)

    for step_index in range(num_steps):
        prefix_products[step_index + 1] = prefix_products[step_index] * step_probabilities[step_index]

    for step_index in range(num_steps - 1, -1, -1):
        suffix_products[step_index] = step_probabilities[step_index] * suffix_products[step_index + 1]

    branch_probabilities = prefix_products[num_steps]
    posterior_weight = branch_probabilities * prior[None, :]
    denom = np.trapz(posterior_weight, phi_grid, axis=1)
    numer = np.trapz(branch_probabilities * phi_prior[None, :], phi_grid, axis=1)
    safe_denom = np.maximum(denom, 1e-300)
    phi_est = numer / safe_denom

    residual = phi_grid[None, :] - phi_est[:, None]
    residual_sq = residual ** 2
    gradient = np.empty_like(control_phases, dtype=float)

    for step_index in range(num_steps):
        branch_probability_derivative = (
            prefix_products[step_index]
            * step_probability_derivatives[step_index]
            * suffix_products[step_index + 1]
        )

        d_denom = np.trapz(branch_probability_derivative * prior[None, :], phi_grid, axis=1)
        d_numer = np.trapz(branch_probability_derivative * phi_prior[None, :], phi_grid, axis=1)
        d_phi_est = (d_numer * safe_denom - numer * d_denom) / (safe_denom ** 2)

        d_mse_phi = np.sum(
            branch_probability_derivative * residual_sq
            - 2.0 * branch_probabilities * residual * d_phi_est[:, None],
            axis=0,
        )
        gradient[step_index] = np.trapz(prior * d_mse_phi, phi_grid)

    return gradient


def tree_analytic_gradient(
    tree_measurement_sizes,
    tree_control_phases,
    delta_phi_value,
    *,
    num_points,
    min_span=math.pi,
):
    """Compute the analytic BMSE gradient for a full-tree strategy."""
    tree_measurement_sizes, tree_control_phases, level_offsets = _validate_tree_control_phases(
        tree_measurement_sizes,
        tree_control_phases,
    )

    num_steps = tree_measurement_sizes.size
    phi_grid = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior = normalized_prior(phi_grid, delta_phi_value)
    phi_prior = phi_grid * prior
    branch_signs = build_branch_signs(num_steps)
    branch_node_indices = _tree_branch_node_indices(num_steps)
    branch_phase_indices = _tree_branch_phase_indices(num_steps)

    num_branches = branch_signs.shape[0]
    num_phi = phi_grid.size

    step_probabilities = np.empty((num_steps, num_branches, num_phi), dtype=float)
    step_probability_derivatives = np.empty_like(step_probabilities)

    for step_index, size in enumerate(tree_measurement_sizes):
        step_signs = branch_signs[:, step_index][:, None]
        current_control_phases = tree_control_phases[branch_phase_indices[step_index]][:, None]
        phase_argument = size * (phi_grid[None, :] - current_control_phases)

        step_probabilities[step_index] = 0.5 * (1.0 + step_signs * np.cos(phase_argument))
        step_probability_derivatives[step_index] = 0.5 * step_signs * size * np.sin(phase_argument)

    prefix_products = np.ones((num_steps + 1, num_branches, num_phi), dtype=float)
    suffix_products = np.ones((num_steps + 1, num_branches, num_phi), dtype=float)

    for step_index in range(num_steps):
        prefix_products[step_index + 1] = prefix_products[step_index] * step_probabilities[step_index]

    for step_index in range(num_steps - 1, -1, -1):
        suffix_products[step_index] = step_probabilities[step_index] * suffix_products[step_index + 1]

    branch_probabilities = prefix_products[num_steps]
    posterior_weight = branch_probabilities * prior[None, :]
    denom = np.trapz(posterior_weight, phi_grid, axis=1)
    numer = np.trapz(branch_probabilities * phi_prior[None, :], phi_grid, axis=1)
    safe_denom = np.maximum(denom, 1e-300)
    phi_est = numer / safe_denom

    residual = phi_grid[None, :] - phi_est[:, None]
    residual_sq = residual ** 2
    gradient = np.zeros_like(tree_control_phases, dtype=float)

    for step_index in range(num_steps):
        base_branch_probability_derivative = (
            prefix_products[step_index]
            * step_probability_derivatives[step_index]
            * suffix_products[step_index + 1]
        )

        num_nodes_at_level = 2 ** step_index
        for node_index in range(num_nodes_at_level):
            node_mask = branch_node_indices[step_index] == node_index
            branch_probability_derivative = base_branch_probability_derivative * node_mask[:, None]

            d_denom = np.trapz(branch_probability_derivative * prior[None, :], phi_grid, axis=1)
            d_numer = np.trapz(branch_probability_derivative * phi_prior[None, :], phi_grid, axis=1)
            d_phi_est = (d_numer * safe_denom - numer * d_denom) / (safe_denom ** 2)

            d_mse_phi = np.sum(
                branch_probability_derivative * residual_sq
                - 2.0 * branch_probabilities * residual * d_phi_est[:, None],
                axis=0,
            )
            gradient[level_offsets[step_index] + node_index] = np.trapz(prior * d_mse_phi, phi_grid)

    return gradient


def optimize_control_phases(
    measurement_sizes,
    control_phases_initial,
    delta_phi_target,
    *,
    num_points_opt,
    num_points_final,
    learning_rate,
    gradient_epsilon,
    n_iterations,
    n_restarts,
    restart_noise,
    random_seed,
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_epsilon=1e-8,
    gradient_clip_norm=None,
    use_adam=True,
    gradient_method="analytic",
    min_span=math.pi,
):
    """Optimize linear control phases at one target prior width."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    control_phases_initial = np.asarray(control_phases_initial, dtype=float)
    rng = np.random.default_rng(random_seed)
    best_result = None

    if gradient_method not in {"analytic", "finite_difference"}:
        raise ValueError("gradient_method must be 'analytic' or 'finite_difference'")

    for restart_index in range(n_restarts):
        if restart_index == 0:
            control_phases = wrap_to_pi(
                control_phases_initial
                + rng.normal(scale=restart_noise, size=control_phases_initial.size)
            )
        else:
            control_phases = rng.uniform(-math.pi, math.pi, size=control_phases_initial.size)

        # Adam first and second moments for this restart.
        m = np.zeros_like(control_phases, dtype=float)
        v = np.zeros_like(control_phases, dtype=float)
        best_local_bmse = None
        best_local_phases = control_phases.copy()
        bmse_history = []

        for iteration_index in range(n_iterations):
            bmse_value = bmse_objective(
                measurement_sizes,
                control_phases,
                delta_phi_target,
                num_points=num_points_opt,
                min_span=min_span,
            )
            bmse_history.append(bmse_value)

            if best_local_bmse is None or bmse_value < best_local_bmse:
                best_local_bmse = bmse_value
                best_local_phases = control_phases.copy()

            if gradient_method == "analytic":
                gradient = analytic_gradient(
                    measurement_sizes,
                    control_phases,
                    delta_phi_target,
                    num_points=num_points_opt,
                    min_span=min_span,
                )
            else:
                gradient = finite_difference_gradient(
                    measurement_sizes,
                    control_phases,
                    delta_phi_target,
                    num_points=num_points_opt,
                    gradient_epsilon=gradient_epsilon,
                    min_span=min_span,
                )

            if gradient_clip_norm is not None and gradient_clip_norm > 0.0:
                gradient_norm = np.linalg.norm(gradient)
                if gradient_norm > gradient_clip_norm:
                    gradient = gradient * (gradient_clip_norm / gradient_norm)

            if use_adam:
                # Accumulate Adam moments.
                m = adam_beta1 * m + (1.0 - adam_beta1) * gradient
                v = adam_beta2 * v + (1.0 - adam_beta2) * (gradient ** 2)

                t = iteration_index + 1
                # Bias correction compensates for zero-initialized moments.
                m_hat = m / (1.0 - adam_beta1 ** t)
                v_hat = v / (1.0 - adam_beta2 ** t)
                update = learning_rate * m_hat / (np.sqrt(v_hat) + adam_epsilon)
            else:
                step_size = learning_rate / math.sqrt(iteration_index + 1.0)
                update = step_size * gradient

            # Keep phases inside the canonical interval after each update.
            control_phases = wrap_to_pi(control_phases - update)

        final_result = compute_scheme(
            measurement_sizes,
            best_local_phases,
            delta_phi_target,
            num_points=num_points_final,
            min_span=min_span,
        )
        result = {
            "control_phases_initial": control_phases_initial.copy(),
            "control_phases_opt": best_local_phases,
            "phi_plot": final_result["phi_plot"],
            "mse_phi": final_result["mse_phi"],
            "bmse": final_result["bmse"],
            "bmse_history": np.asarray(bmse_history, dtype=float),
        }

        if best_result is None or result["bmse"] < best_result["bmse"]:
            best_result = result

    return best_result


def optimize_tree_control_phases(
    tree_measurement_sizes,
    tree_control_phases_initial,
    delta_phi_target,
    *,
    num_points_opt,
    num_points_final,
    learning_rate,
    gradient_epsilon,
    n_iterations,
    n_restarts,
    restart_noise,
    random_seed,
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_epsilon=1e-8,
    gradient_clip_norm=None,
    use_adam=True,
    gradient_method="analytic",
    min_span=math.pi,
):
    """Optimize all full-tree node phases at one target prior width."""
    tree_measurement_sizes, tree_control_phases_initial, _ = _validate_tree_control_phases(
        tree_measurement_sizes,
        tree_control_phases_initial,
    )
    rng = np.random.default_rng(random_seed)
    best_result = None

    if gradient_method not in {"analytic", "finite_difference"}:
        raise ValueError("gradient_method must be 'analytic' or 'finite_difference'")

    for restart_index in range(n_restarts):
        if restart_index == 0:
            tree_control_phases = wrap_to_pi(
                tree_control_phases_initial
                + rng.normal(scale=restart_noise, size=tree_control_phases_initial.size)
            )
        else:
            tree_control_phases = rng.uniform(-math.pi, math.pi, size=tree_control_phases_initial.size)

        m = np.zeros_like(tree_control_phases, dtype=float)
        v = np.zeros_like(tree_control_phases, dtype=float)
        best_local_bmse = None
        best_local_phases = tree_control_phases.copy()
        bmse_history = []

        for iteration_index in range(n_iterations):
            bmse_value = tree_bmse_objective(
                tree_measurement_sizes,
                tree_control_phases,
                delta_phi_target,
                num_points=num_points_opt,
                min_span=min_span,
            )
            bmse_history.append(bmse_value)

            if best_local_bmse is None or bmse_value < best_local_bmse:
                best_local_bmse = bmse_value
                best_local_phases = tree_control_phases.copy()

            if gradient_method == "analytic":
                gradient = tree_analytic_gradient(
                    tree_measurement_sizes,
                    tree_control_phases,
                    delta_phi_target,
                    num_points=num_points_opt,
                    min_span=min_span,
                )
            else:
                gradient = _tree_finite_difference_gradient(
                    tree_measurement_sizes,
                    tree_control_phases,
                    delta_phi_target,
                    num_points=num_points_opt,
                    gradient_epsilon=gradient_epsilon,
                    min_span=min_span,
                )

            if gradient_clip_norm is not None and gradient_clip_norm > 0.0:
                gradient_norm = np.linalg.norm(gradient)
                if gradient_norm > gradient_clip_norm:
                    gradient = gradient * (gradient_clip_norm / gradient_norm)

            if use_adam:
                m = adam_beta1 * m + (1.0 - adam_beta1) * gradient
                v = adam_beta2 * v + (1.0 - adam_beta2) * (gradient ** 2)

                t = iteration_index + 1
                m_hat = m / (1.0 - adam_beta1 ** t)
                v_hat = v / (1.0 - adam_beta2 ** t)
                update = learning_rate * m_hat / (np.sqrt(v_hat) + adam_epsilon)
            else:
                step_size = learning_rate / math.sqrt(iteration_index + 1.0)
                update = step_size * gradient

            tree_control_phases = wrap_to_pi(tree_control_phases - update)

        final_result = compute_tree_scheme(
            tree_measurement_sizes,
            best_local_phases,
            delta_phi_target,
            num_points=num_points_final,
            min_span=min_span,
        )
        result = {
            "control_phases_initial": tree_control_phases_initial.copy(),
            "control_phases_opt": best_local_phases,
            "phi_plot": final_result["phi_plot"],
            "mse_phi": final_result["mse_phi"],
            "bmse": final_result["bmse"],
            "bmse_history": np.asarray(bmse_history, dtype=float),
        }

        if best_result is None or result["bmse"] < best_result["bmse"]:
            best_result = result

    return best_result


def _compute_bmse_scan_point(args):
    (
        scan_index,
        delta_phi_value,
        measurement_sizes,
        control_phases,
        num_points,
        min_span,
    ) = args
    return scan_index, bmse_objective(
        measurement_sizes,
        control_phases,
        delta_phi_value,
        num_points=num_points,
        min_span=min_span,
    )


def _compute_tree_bmse_scan_point(args):
    (
        scan_index,
        delta_phi_value,
        tree_measurement_sizes,
        tree_control_phases,
        num_points,
        min_span,
    ) = args
    return scan_index, tree_bmse_objective(
        tree_measurement_sizes,
        tree_control_phases,
        delta_phi_value,
        num_points=num_points,
        min_span=min_span,
    )


def compute_bmse_scan(
    measurement_sizes,
    control_phases,
    delta_phi_scan,
    *,
    num_points,
    min_span=math.pi,
    n_jobs=1,
):
    """Scan a fixed linear strategy over prior widths."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    control_phases = np.asarray(control_phases, dtype=float)
    delta_phi_scan = np.asarray(delta_phi_scan, dtype=float)
    n_jobs = _validate_n_jobs(n_jobs)
    bmse_scan = np.empty_like(delta_phi_scan, dtype=float)

    scan_args = [
        (
            scan_index,
            float(delta_phi_value),
            measurement_sizes,
            control_phases,
            num_points,
            min_span,
        )
        for scan_index, delta_phi_value in enumerate(delta_phi_scan)
    ]

    if n_jobs == 1:
        for scan_args_item in scan_args:
            scan_index, bmse_value = _compute_bmse_scan_point(scan_args_item)
            bmse_scan[scan_index] = bmse_value
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for scan_index, bmse_value in executor.map(_compute_bmse_scan_point, scan_args):
                bmse_scan[scan_index] = bmse_value

    bmse_ratio_scan = np.sqrt(bmse_scan) / delta_phi_scan
    return bmse_scan, bmse_ratio_scan


def compute_tree_bmse_scan(
    tree_measurement_sizes,
    tree_control_phases,
    delta_phi_scan,
    *,
    num_points,
    min_span=math.pi,
    n_jobs=1,
):
    """Scan a fixed full-tree strategy over prior widths."""
    tree_measurement_sizes = np.asarray(tree_measurement_sizes, dtype=float)
    tree_control_phases = np.asarray(tree_control_phases, dtype=float)
    delta_phi_scan = np.asarray(delta_phi_scan, dtype=float)
    n_jobs = _validate_n_jobs(n_jobs)
    bmse_scan = np.empty_like(delta_phi_scan, dtype=float)

    scan_args = [
        (
            scan_index,
            float(delta_phi_value),
            tree_measurement_sizes,
            tree_control_phases,
            num_points,
            min_span,
        )
        for scan_index, delta_phi_value in enumerate(delta_phi_scan)
    ]

    if n_jobs == 1:
        for scan_args_item in scan_args:
            scan_index, bmse_value = _compute_tree_bmse_scan_point(scan_args_item)
            bmse_scan[scan_index] = bmse_value
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for scan_index, bmse_value in executor.map(_compute_tree_bmse_scan_point, scan_args):
                bmse_scan[scan_index] = bmse_value

    bmse_ratio_scan = np.sqrt(bmse_scan) / delta_phi_scan
    return bmse_scan, bmse_ratio_scan


def save_strategy_data(
    output_path,
    *,
    strategy_id,
    strategy_label,
    measurement_sizes,
    control_phases_initial,
    control_phases_opt,
    delta_phi_target,
    phi_plot,
    mse_phi,
    bmse,
    delta_phi_scan,
    bmse_scan,
    bmse_ratio_scan,
    tree_control_phases_initial=None,
    tree_control_phases_opt=None,
    tree_level_offsets=None,
):
    """Save a strategy result using the shared backward-compatible .npz schema."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    measurement_sizes_array = np.asarray(measurement_sizes, dtype=float)
    if np.allclose(measurement_sizes_array, np.round(measurement_sizes_array)):
        measurement_sizes_array = np.asarray(np.round(measurement_sizes_array), dtype=int)

    save_payload = {
        "strategy_id": np.array(strategy_id),
        "strategy_label": np.array(strategy_label),
        "measurement_sizes": measurement_sizes_array,
        "control_phases_initial": np.asarray(control_phases_initial, dtype=float),
        "control_phases_opt": np.asarray(control_phases_opt, dtype=float),
        "delta_phi_target": np.array(delta_phi_target, dtype=float),
        "phi_plot": np.asarray(phi_plot, dtype=float),
        "mse_phi": np.asarray(mse_phi, dtype=float),
        "bmse": np.array(bmse, dtype=float),
        "delta_phi_scan": np.asarray(delta_phi_scan, dtype=float),
        "bmse_scan": np.asarray(bmse_scan, dtype=float),
        "bmse_ratio_scan": np.asarray(bmse_ratio_scan, dtype=float),
    }

    if tree_control_phases_initial is not None:
        save_payload["tree_control_phases_initial"] = np.asarray(tree_control_phases_initial, dtype=float)
    if tree_control_phases_opt is not None:
        save_payload["tree_control_phases_opt"] = np.asarray(tree_control_phases_opt, dtype=float)
    if tree_level_offsets is not None:
        save_payload["tree_level_offsets"] = np.asarray(tree_level_offsets, dtype=int)

    np.savez_compressed(output_path, **save_payload)


def format_phase(value):
    """输入: value 是一个以弧度表示的 control phase。
    作用: 将相位转换成适合命令行输出的人类可读字符串。
    输出: 返回同时包含弧度值和 pi 倍数表示的格式化字符串。
    """
    return f"{value:.6f} rad ({value / math.pi:.6f} pi)"


@lru_cache(maxsize=None)
def binomial_coefficients(n_qubits):
    """输入: n_qubits 是总粒子/量子比特数。
    作用: 缓存 CSS 和 Dicke 基展开中使用的二项式系数。
    输出: 返回一维数组 [C(n_qubits, 0), ..., C(n_qubits, n_qubits)]。
    """
    return np.array([math.comb(n_qubits, n) for n in range(n_qubits + 1)], dtype=float)


def compute_css_scheme(n_qubits, delta_phi_value, *, num_points, min_span=math.pi):
    """Evaluate the finite-N CSS benchmark under the shared Bayesian MSE metric."""
    phi_plot = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior_css = normalized_prior(phi_plot, delta_phi_value)

    q_plot = 0.5 * (1.0 + np.sin(phi_plot))
    outcomes = np.arange(n_qubits + 1)
    binom_coeff = binomial_coefficients(n_qubits)[:, None]

    p_outcome = (
        binom_coeff
        * (q_plot[None, :] ** outcomes[:, None])
        * ((1.0 - q_plot)[None, :] ** (n_qubits - outcomes)[:, None])
    )

    denom = np.trapz(p_outcome * prior_css, phi_plot, axis=1)
    numer = np.trapz(p_outcome * (phi_plot * prior_css), phi_plot, axis=1)
    phi_est = numer / np.maximum(denom, 1e-300)

    mse_phi = np.sum(
        p_outcome * (phi_plot[None, :] - phi_est[:, None]) ** 2,
        axis=0,
    )
    bmse = np.trapz(prior_css * mse_phi, phi_plot)

    return {
        "phi_plot": phi_plot,
        "mse_phi": mse_phi,
        "bmse": bmse,
        "phi_est": phi_est,
    }


def css_state_in_dicke_basis(n_qubits):
    """输入: n_qubits 是 CSS 的粒子数。
    作用: 构造对称 Dicke 基底中的 x 极化 coherent spin state。
    输出: 返回长度为 n_qubits + 1 的归一化一维复振幅数组。
    """
    return np.sqrt(binomial_coefficients(n_qubits)) / (2.0 ** (n_qubits / 2.0))


def prepare_oqi_kernels(n_qubits, phi_plot, prior_plot):
    """输入: n_qubits 是系统大小, phi_plot 是相位网格, prior_plot 是该
    网格上的归一化先验。
    作用: 预计算有限 N 的 OQI 迭代中会反复用到的相位平均 kernel。
    输出: 返回 (m_vals, g0_minus, g1_minus, g0_plus, g1_plus)。
    """
    m_vals = np.arange(n_qubits + 1, dtype=float) - n_qubits / 2.0
    delta_m = m_vals[:, None] - m_vals[None, :]

    phase_plus = np.exp(1j * phi_plot[:, None, None] * delta_m[None, :, :])
    phase_minus = np.conjugate(phase_plus)

    g0_minus = np.trapz(
        prior_plot[:, None, None] * phase_minus,
        phi_plot,
        axis=0,
    )
    g1_minus = np.trapz(
        (phi_plot * prior_plot)[:, None, None] * phase_minus,
        phi_plot,
        axis=0,
    )

    g0_plus = np.conjugate(g0_minus)
    g1_plus = np.conjugate(g1_minus)
    return m_vals, g0_minus, g1_minus, g0_plus, g1_plus


def solve_optimal_L(s_matrix, t_matrix, eps=1e-14):
    """输入: s_matrix 和 t_matrix 定义 Sylvester 方程 S L + L S = 2 T,
    eps 是在本征基中使用的分母截断阈值。
    作用: 求解 OQI 更新中需要的 Hermitian 估计算符 L。
    输出: 返回满足该正则化方程的 Hermitian 矩阵 L。
    """
    eigvals, eigvecs = np.linalg.eigh(s_matrix)
    t_tilde = eigvecs.conj().T @ t_matrix @ eigvecs

    denom = eigvals[:, None] + eigvals[None, :]
    l_tilde = np.zeros_like(t_tilde, dtype=complex)

    mask = denom > eps
    l_tilde[mask] = 2.0 * t_tilde[mask] / denom[mask]

    l_matrix = eigvecs @ l_tilde @ eigvecs.conj().T
    l_matrix = 0.5 * (l_matrix + l_matrix.conj().T)
    return l_matrix


def compute_oqi_scheme(
    n_qubits,
    delta_phi_value,
    *,
    num_points,
    max_iter,
    tol,
    psi_init=None,
    min_span=math.pi,
):
    """Run finite-N OQI iteration and evaluate the resulting estimator."""
    phi_plot = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior_oqi = normalized_prior(phi_plot, delta_phi_value)

    m_vals, g0_minus, g1_minus, g0_plus, g1_plus = prepare_oqi_kernels(
        n_qubits,
        phi_plot,
        prior_oqi,
    )

    if psi_init is None:
        psi = css_state_in_dicke_basis(n_qubits).astype(complex)
    else:
        psi = np.asarray(psi_init, dtype=complex)
        psi /= np.linalg.norm(psi)

    previous_bmse = None

    for _ in range(max_iter):
        rho = np.outer(psi, psi.conj())

        s_matrix = rho * g0_minus
        t_matrix = rho * g1_minus
        l_matrix = solve_optimal_L(s_matrix, t_matrix)

        k_matrix = (l_matrix @ l_matrix) * g0_plus - 2.0 * l_matrix * g1_plus
        k_matrix = 0.5 * (k_matrix + k_matrix.conj().T)

        eigvals_k, eigvecs_k = np.linalg.eigh(k_matrix)
        psi_new = eigvecs_k[:, np.argmin(eigvals_k)]

        if np.real(np.vdot(psi_new, psi)) < 0.0:
            psi_new = -psi_new

        psi = psi_new / np.linalg.norm(psi_new)

        rho = np.outer(psi, psi.conj())
        s_matrix = rho * g0_minus
        t_matrix = rho * g1_minus
        l_matrix = solve_optimal_L(s_matrix, t_matrix)
        bmse_iter = delta_phi_value ** 2 - np.real(np.trace(t_matrix @ l_matrix))

        if previous_bmse is not None and abs(bmse_iter - previous_bmse) < tol:
            break
        previous_bmse = bmse_iter

    estimator_values, measurement_vectors = np.linalg.eigh(l_matrix)

    phase_factors = np.exp(-1j * phi_plot[None, :] * m_vals[:, None])
    psi_phi = phase_factors * psi[:, None]

    overlaps = measurement_vectors.conj().T @ psi_phi
    p_outcome = np.abs(overlaps) ** 2

    mse_phi = np.sum(
        p_outcome * (phi_plot[None, :] - estimator_values[:, None]) ** 2,
        axis=0,
    )
    bmse = np.trapz(prior_oqi * mse_phi, phi_plot)

    return {
        "phi_plot": phi_plot,
        "mse_phi": mse_phi,
        "bmse": bmse,
        "psi_opt": psi,
        "L_opt": l_matrix,
        "estimator_values": estimator_values,
    }
