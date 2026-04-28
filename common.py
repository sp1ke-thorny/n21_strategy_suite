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
    """Return parity-measurement probability for one sign and control phase."""
    return 0.5 * (1.0 + sign * np.cos(k * (phi - control_phase)))


def make_phi_grid(delta_phi_value, num_points, min_span=math.pi):
    """Build a symmetric phase grid used for integration and plotting."""
    phi_int_max = max(6.0 * delta_phi_value, min_span)
    return np.linspace(-phi_int_max, phi_int_max, num_points)


def normalized_prior(phi_grid, delta_phi_value):
    """Return a normalized Gaussian prior on the provided phase grid."""
    prior = np.exp(-0.5 * (phi_grid / delta_phi_value) ** 2)
    # Normalize the unscaled Gaussian so later BMSE integrals are weighted correctly.
    prior /= np.trapz(prior, phi_grid)
    return prior


@lru_cache(maxsize=None)
def build_branch_signs(num_steps):
    """Enumerate all complete +/-1 measurement branches."""
    return np.array(list(itertools.product((1.0, -1.0), repeat=num_steps)), dtype=float)


def compute_branch_probabilities(branch_signs, measurement_sizes, control_phases, phi_grid):
    """Compute p(branch | phi) for a fixed linear control strategy."""
    branch_probabilities = np.ones((branch_signs.shape[0], phi_grid.size))

    for step_index, (size, control_phase) in enumerate(zip(measurement_sizes, control_phases)):
        step_signs = branch_signs[:, step_index][:, None]
        # Reuse the single-step parity model for every branch at this step.
        step_probability = parity_prob(step_signs, size, phi_grid[None, :], control_phase)
        branch_probabilities *= step_probability

    return branch_probabilities


def wrap_to_pi(control_phases):
    """Wrap phase values into the canonical [-pi, pi) interval."""
    return (np.asarray(control_phases, dtype=float) + math.pi) % (2.0 * math.pi) - math.pi


def normalize_density(density, phi_grid):
    """Normalize a one-dimensional density over the phase grid."""
    density = np.asarray(density, dtype=float)
    normalization = np.maximum(np.trapz(density, phi_grid), 1e-300)
    return density / normalization


def posterior_mean(density, phi_grid):
    """Return the posterior mean phase on the grid."""
    # Work with a normalized posterior before taking the expectation.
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
    """Return the MATLAB-style adaptive feedback likelihood."""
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
    """Apply one measurement likelihood and renormalize the posterior."""
    # Convert the observed outcome into a likelihood over the full phase grid.
    likelihood = adaptive_feedback_parity_prob(
        outcome,
        measurement_size,
        phi_grid,
        control_theta,
        visibility=visibility,
        detection_fidelity=detection_fidelity,
    )
    # Bayes update: posterior is proportional to previous density times likelihood.
    return normalize_density(current_density * likelihood, phi_grid)


def matlab_feedback_control_theta(
    current_density,
    measurement_size,
    phi_grid,
    *,
    visibility=0.996,
    detection_fidelity=1.0,
):
    """Compute the next MATLAB-style feedback control angle."""
    # Keep the posterior normalized before extracting Fourier moments.
    current_density = normalize_density(current_density, phi_grid)
    # First and second moments drive the analytic feedback rule.
    c1 = np.trapz(current_density * np.exp(1j * measurement_size * phi_grid), phi_grid)
    c2 = np.trapz(current_density * np.exp(1j * 2.0 * measurement_size * phi_grid), phi_grid)

    contrast = visibility * detection_fidelity
    alpha_c = np.angle(c1 ** 2 - (contrast ** 2) * c2)
    e_minus = np.exp(-1j * alpha_c)
    e_plus = np.exp(1j * alpha_c)

    denominator = e_minus - e_plus * (np.conjugate(c2) ** 2)
    if abs(denominator) < 1e-14:
        # Fall back to the first moment when the analytic denominator is singular.
        return float(wrap_to_pi(np.angle(c1)))

    numerator = 2j * np.imag(e_minus * c2) - (1.0 - abs(c2) ** 2)
    theta_candidate = np.angle(np.sqrt(numerator / denominator))

    if not np.isfinite(theta_candidate):
        theta_candidate = np.angle(c1)

    # Expose control angles in the same canonical phase interval as other strategies.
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
    """Sample one +/-1 outcome from the adaptive feedback likelihood."""
    # First compute p(+1 | phi_true), then draw the Bernoulli outcome.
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
    # Midpoint quantiles give deterministic stratified Gaussian samples.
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

    # The first control phase is user supplied; theta is k times that phase.
    current_theta = float(wrap_to_pi(measurement_sizes[0] * initial_control_phase))

    for step_index, measurement_size in enumerate(measurement_sizes):
        control_theta = current_theta
        control_phase = float(wrap_to_pi(control_theta / measurement_size))

        # Sample the actual measurement result for this simulated trajectory.
        outcome = sample_measurement_outcome(
            phi_true,
            measurement_size,
            control_theta,
            rng,
        )
        # Feed that outcome back into the posterior used by the next step.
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
        # Store the running Bayes estimator after this measurement.
        phi_estimates[step_index] = posterior_mean(current_density, phi_grid)

        if step_index + 1 < measurement_sizes.size:
            next_measurement_size = measurement_sizes[step_index + 1]
            # Choose the next control theta from the updated posterior.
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
    # Public wrapper builds the grid and prior once, then delegates to the grid helper.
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

    # Run the trajectory on the precomputed grid to avoid repeating setup code.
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
    # All trajectories for this delta_phi reuse the same grid and prior.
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
        # Fixed nodes remove outer prior-sampling noise from the average.
        phi_true_standard_samples = _standard_normal_quantiles(num_phi_nodes)

        for node_index in range(num_phi_nodes):
            # Fixed Gaussian nodes: remove outer phi_true sampling noise while keeping outcome Monte Carlo.
            phi_true = float(delta_phi_value * phi_true_standard_samples[node_index])
            phi_true = float(np.clip(phi_true, -phi_limit, phi_limit))
            for outcome_index in range(num_outcome_trajectories):
                trajectory_index = node_index * num_outcome_trajectories + outcome_index
                # Only outcomes are random here; phi_true is fixed by the node.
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
        # Stratified quantiles keep the same common random numbers across scans.
        phi_true_standard_samples = _standard_normal_quantiles(num_trajectories)

        for trajectory_index in range(num_trajectories):
            # Online variance reduction: stratified Gaussian quantiles are symmetric about zero,
            # so this gives stratified sampling and antithetic pairs at the same time.
            phi_true = float(delta_phi_value * phi_true_standard_samples[trajectory_index])
            phi_true = float(np.clip(phi_true, -phi_limit, phi_limit))
            # Reuse the precomputed grid and prior for each trajectory.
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
    """Validate and normalize the process-count setting."""
    n_jobs = int(n_jobs)
    if n_jobs < 1:
        raise ValueError("n_jobs must be at least 1")
    return n_jobs


def _compute_feedback_scan_point(args):
    """Worker entry point for one online-feedback scan point."""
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
    # ProcessPoolExecutor calls this top-level function for Windows compatibility.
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
    # Validate once before building serial or parallel scan jobs.
    n_jobs = _validate_n_jobs(n_jobs)
    bmse_scan = np.empty_like(delta_phi_scan, dtype=float)

    # Package one independent task per delta_phi point.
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
        # Parallel workers evaluate different prior widths independently.
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for scan_index, bmse_value in executor.map(_compute_feedback_scan_point, scan_args):
                bmse_scan[scan_index] = bmse_value

    bmse_ratio_scan = np.sqrt(bmse_scan) / delta_phi_scan

    return {
        "bmse_scan": bmse_scan,
        "bmse_ratio_scan": bmse_ratio_scan,
    }


def _tree_level_offsets(num_steps):
    """Return starting offsets for each flattened feedback-tree level."""
    return 2 ** np.arange(num_steps, dtype=int) - 1


@lru_cache(maxsize=None)
def _tree_branch_node_indices(num_steps):
    """Map each branch prefix to its node index at every tree level."""
    # Start from the same complete branch table used by fixed linear strategies.
    branch_signs = build_branch_signs(num_steps)
    num_branches = branch_signs.shape[0]
    branch_node_indices = np.zeros((num_steps, num_branches), dtype=int)

    # Encode measurement prefixes as binary bits: +1 -> 0, -1 -> 1.
    prefix_indices = np.zeros(num_branches, dtype=int)
    for step_index in range(1, num_steps):
        prefix_bits = (branch_signs[:, step_index - 1] < 0.0).astype(int)
        prefix_indices = (prefix_indices << 1) | prefix_bits
        branch_node_indices[step_index] = prefix_indices

    return branch_node_indices


@lru_cache(maxsize=None)
def _tree_branch_phase_indices(num_steps):
    """Map each branch and level to a flattened tree phase index."""
    # Convert per-level node indices into absolute indices in the phase vector.
    level_offsets = _tree_level_offsets(num_steps)
    return level_offsets[:, None] + _tree_branch_node_indices(num_steps)


def _validate_tree_control_phases(tree_measurement_sizes, tree_control_phases):
    """Validate feedback-tree phase vector shape and return level offsets."""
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

    # The level offsets are returned with the normalized arrays for downstream reuse.
    return tree_measurement_sizes, tree_control_phases, _tree_level_offsets(num_steps)


def compute_scheme(measurement_sizes, control_phases, delta_phi_value, *, num_points, min_span=math.pi):
    """Evaluate a fixed linear phase-control strategy under Bayesian MSE."""
    measurement_sizes = np.asarray(measurement_sizes, dtype=float)
    control_phases = np.asarray(control_phases, dtype=float)

    if measurement_sizes.shape != control_phases.shape:
        raise ValueError("measurement_sizes and control_phases must have the same shape")

    # Build the integration grid and prior for this specific prior width.
    phi_plot = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior = normalized_prior(phi_plot, delta_phi_value)
    # Enumerate all possible measurement records for this schedule.
    branch_signs = build_branch_signs(measurement_sizes.size)

    # Compute likelihood p(branch | phi) for every branch and grid point.
    branch_probabilities = compute_branch_probabilities(
        branch_signs,
        measurement_sizes,
        control_phases,
        phi_plot,
    )

    # Convert likelihoods into posterior weights for each branch.
    posterior_weight = branch_probabilities * prior[None, :]
    denom = np.trapz(posterior_weight, phi_plot, axis=1)
    numer = np.trapz(phi_plot[None, :] * posterior_weight, phi_plot, axis=1)
    phi_est = numer / np.maximum(denom, 1e-300)

    # Average branch-wise squared error at each true phase.
    mse_phi = np.sum(
        branch_probabilities * (phi_plot[None, :] - phi_est[:, None]) ** 2,
        axis=0,
    )
    # Integrate MSE(phi) against the prior to get BMSE.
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
    # Validate tree shape before indexing into flattened node phases.
    tree_measurement_sizes, tree_control_phases, level_offsets = _validate_tree_control_phases(
        tree_measurement_sizes,
        tree_control_phases,
    )

    num_steps = tree_measurement_sizes.size
    # Build the integration grid, prior, branch table, and tree index map.
    phi_plot = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior = normalized_prior(phi_plot, delta_phi_value)
    branch_signs = build_branch_signs(num_steps)
    branch_phase_indices = _tree_branch_phase_indices(num_steps)

    branch_probabilities = np.ones((branch_signs.shape[0], phi_plot.size), dtype=float)

    for step_index, size in enumerate(tree_measurement_sizes):
        step_signs = branch_signs[:, step_index][:, None]
        current_control_phases = tree_control_phases[branch_phase_indices[step_index]][:, None]
        # Each branch can use a different control phase at the same level.
        step_probability = parity_prob(step_signs, size, phi_plot[None, :], current_control_phases)
        branch_probabilities *= step_probability

    # Posterior weights and estimates follow the same BMSE definition as linear schemes.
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
    # Use the full scheme evaluator and expose only the scalar objective.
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
    # Use the full tree evaluator and expose only the scalar objective.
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
    """Estimate the linear-strategy BMSE gradient by central differences."""
    gradient = np.zeros_like(control_phases, dtype=float)

    for idx in range(control_phases.size):
        phases_plus = control_phases.copy()
        phases_minus = control_phases.copy()

        phases_plus[idx] = wrap_to_pi(phases_plus[idx] + gradient_epsilon)
        phases_minus[idx] = wrap_to_pi(phases_minus[idx] - gradient_epsilon)

        # Evaluate the objective on both sides of the current phase.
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
    """Estimate the tree-strategy BMSE gradient by central differences."""
    gradient = np.zeros_like(tree_control_phases, dtype=float)

    for idx in range(tree_control_phases.size):
        phases_plus = tree_control_phases.copy()
        phases_minus = tree_control_phases.copy()

        phases_plus[idx] = wrap_to_pi(phases_plus[idx] + gradient_epsilon)
        phases_minus[idx] = wrap_to_pi(phases_minus[idx] - gradient_epsilon)

        # Evaluate the tree objective on both sides of the current node phase.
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
    # Build grid, prior, and branch likelihood tables needed for analytic derivatives.
    phi_grid = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior = normalized_prior(phi_grid, delta_phi_value)
    phi_prior = phi_grid * prior
    branch_signs = build_branch_signs(num_steps)

    num_branches = branch_signs.shape[0]
    num_phi = phi_grid.size

    step_probabilities = np.empty((num_steps, num_branches, num_phi), dtype=float)
    step_probability_derivatives = np.empty_like(step_probabilities)

    # Cache each step probability and derivative before forming products.
    for step_index, (size, control_phase) in enumerate(zip(measurement_sizes, control_phases)):
        step_signs = branch_signs[:, step_index][:, None]
        phase_argument = size * (phi_grid[None, :] - control_phase)

        step_probabilities[step_index] = 0.5 * (1.0 + step_signs * np.cos(phase_argument))
        # d/dPhi 0.5 * (1 + sign * cos(k * (phi - Phi))).
        step_probability_derivatives[step_index] = 0.5 * step_signs * size * np.sin(phase_argument)

    prefix_products = np.ones((num_steps + 1, num_branches, num_phi), dtype=float)
    suffix_products = np.ones((num_steps + 1, num_branches, num_phi), dtype=float)

    # Prefix/suffix products let one phase derivative omit its own step cleanly.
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
        # Differentiate p(branch | phi) with respect to this control phase only.
        branch_probability_derivative = (
            prefix_products[step_index]
            * step_probability_derivatives[step_index]
            * suffix_products[step_index + 1]
        )

        # Propagate the derivative through the Bayes estimator for each branch.
        d_denom = np.trapz(branch_probability_derivative * prior[None, :], phi_grid, axis=1)
        d_numer = np.trapz(branch_probability_derivative * phi_prior[None, :], phi_grid, axis=1)
        d_phi_est = (d_numer * safe_denom - numer * d_denom) / (safe_denom ** 2)

        # Integrate dMSE(phi) against the prior to obtain dBMSE/dPhi.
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
    # Tree gradients share the linear math but split derivatives by node.
    tree_measurement_sizes, tree_control_phases, level_offsets = _validate_tree_control_phases(
        tree_measurement_sizes,
        tree_control_phases,
    )

    num_steps = tree_measurement_sizes.size
    # Build grid, prior, branch table, and tree index maps once.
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

    # Cache per-step probabilities and their derivatives for all branches.
    for step_index, size in enumerate(tree_measurement_sizes):
        step_signs = branch_signs[:, step_index][:, None]
        current_control_phases = tree_control_phases[branch_phase_indices[step_index]][:, None]
        phase_argument = size * (phi_grid[None, :] - current_control_phases)

        step_probabilities[step_index] = 0.5 * (1.0 + step_signs * np.cos(phase_argument))
        step_probability_derivatives[step_index] = 0.5 * step_signs * size * np.sin(phase_argument)

    prefix_products = np.ones((num_steps + 1, num_branches, num_phi), dtype=float)
    suffix_products = np.ones((num_steps + 1, num_branches, num_phi), dtype=float)

    # Prefix/suffix products isolate the differentiated tree level.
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
        # Start with the derivative for this whole level.
        base_branch_probability_derivative = (
            prefix_products[step_index]
            * step_probability_derivatives[step_index]
            * suffix_products[step_index + 1]
        )

        num_nodes_at_level = 2 ** step_index
        for node_index in range(num_nodes_at_level):
            # Keep only branches that visit the current node.
            node_mask = branch_node_indices[step_index] == node_index
            branch_probability_derivative = base_branch_probability_derivative * node_mask[:, None]

            # Differentiate the branch-specific Bayes estimator.
            d_denom = np.trapz(branch_probability_derivative * prior[None, :], phi_grid, axis=1)
            d_numer = np.trapz(branch_probability_derivative * phi_prior[None, :], phi_grid, axis=1)
            d_phi_est = (d_numer * safe_denom - numer * d_denom) / (safe_denom ** 2)

            # Store the node gradient in the flattened tree phase vector.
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
            # First restart begins near the user-provided initial phases.
            control_phases = wrap_to_pi(
                control_phases_initial
                + rng.normal(scale=restart_noise, size=control_phases_initial.size)
            )
        else:
            # Later restarts sample the full phase interval.
            control_phases = rng.uniform(-math.pi, math.pi, size=control_phases_initial.size)

        # Adam first and second moments for this restart.
        m = np.zeros_like(control_phases, dtype=float)
        v = np.zeros_like(control_phases, dtype=float)
        best_local_bmse = None
        best_local_phases = control_phases.copy()
        bmse_history = []

        for iteration_index in range(n_iterations):
            # Evaluate the current phases before computing the next gradient step.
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
                # Analytic gradients are faster for the standard fixed-phase schemes.
                gradient = analytic_gradient(
                    measurement_sizes,
                    control_phases,
                    delta_phi_target,
                    num_points=num_points_opt,
                    min_span=min_span,
                )
            else:
                # Finite differences are kept as a slower validation fallback.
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

        # Re-evaluate the best phases on the higher-resolution final grid.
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
            # First restart begins near the user-provided tree phases.
            tree_control_phases = wrap_to_pi(
                tree_control_phases_initial
                + rng.normal(scale=restart_noise, size=tree_control_phases_initial.size)
            )
        else:
            # Later restarts sample all flattened tree phases uniformly.
            tree_control_phases = rng.uniform(-math.pi, math.pi, size=tree_control_phases_initial.size)

        m = np.zeros_like(tree_control_phases, dtype=float)
        v = np.zeros_like(tree_control_phases, dtype=float)
        best_local_bmse = None
        best_local_phases = tree_control_phases.copy()
        bmse_history = []

        for iteration_index in range(n_iterations):
            # Evaluate the current tree before computing the next gradient step.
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
                # Analytic gradients differentiate each tree node directly.
                gradient = tree_analytic_gradient(
                    tree_measurement_sizes,
                    tree_control_phases,
                    delta_phi_target,
                    num_points=num_points_opt,
                    min_span=min_span,
                )
            else:
                # Finite differences are kept as a slower validation fallback.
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

            # Keep all flattened node phases inside the canonical interval.
            tree_control_phases = wrap_to_pi(tree_control_phases - update)

        # Re-evaluate the best tree on the higher-resolution final grid.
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
    """Worker entry point for one fixed-linear-strategy scan point."""
    (
        scan_index,
        delta_phi_value,
        measurement_sizes,
        control_phases,
        num_points,
        min_span,
    ) = args
    # Keep the worker picklable by calling only top-level functions.
    return scan_index, bmse_objective(
        measurement_sizes,
        control_phases,
        delta_phi_value,
        num_points=num_points,
        min_span=min_span,
    )


def _compute_tree_bmse_scan_point(args):
    """Worker entry point for one fixed-tree-strategy scan point."""
    (
        scan_index,
        delta_phi_value,
        tree_measurement_sizes,
        tree_control_phases,
        num_points,
        min_span,
    ) = args
    # Keep the worker picklable by calling only top-level functions.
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
    # Validate once before building serial or parallel scan jobs.
    n_jobs = _validate_n_jobs(n_jobs)
    bmse_scan = np.empty_like(delta_phi_scan, dtype=float)

    # Package one independent task per delta_phi point.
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
        # Parallel workers evaluate different prior widths independently.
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
    # Validate once before building serial or parallel scan jobs.
    n_jobs = _validate_n_jobs(n_jobs)
    bmse_scan = np.empty_like(delta_phi_scan, dtype=float)

    # Package one independent task per delta_phi point.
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
        # Parallel workers evaluate different prior widths independently.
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
    # Ensure the data directory exists before writing the compressed payload.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    measurement_sizes_array = np.asarray(measurement_sizes, dtype=float)
    if np.allclose(measurement_sizes_array, np.round(measurement_sizes_array)):
        # Preserve integer schedules as integer arrays for backward compatibility.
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
        # Tree-specific metadata is optional so older linear strategies keep the same schema.
        save_payload["tree_control_phases_initial"] = np.asarray(tree_control_phases_initial, dtype=float)
    if tree_control_phases_opt is not None:
        save_payload["tree_control_phases_opt"] = np.asarray(tree_control_phases_opt, dtype=float)
    if tree_level_offsets is not None:
        save_payload["tree_level_offsets"] = np.asarray(tree_level_offsets, dtype=int)

    np.savez_compressed(output_path, **save_payload)


def format_phase(value):
    """Format a phase value in radians and multiples of pi."""
    return f"{value:.6f} rad ({value / math.pi:.6f} pi)"


@lru_cache(maxsize=None)
def binomial_coefficients(n_qubits):
    """Return cached binomial coefficients for n_qubits."""
    return np.array([math.comb(n_qubits, n) for n in range(n_qubits + 1)], dtype=float)


def compute_css_scheme(n_qubits, delta_phi_value, *, num_points, min_span=math.pi):
    """Evaluate the finite-N CSS benchmark under the shared Bayesian MSE metric."""
    phi_plot = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior_css = normalized_prior(phi_plot, delta_phi_value)

    q_plot = 0.5 * (1.0 + np.sin(phi_plot))
    outcomes = np.arange(n_qubits + 1)
    # Binomial coefficients define the CSS measurement distribution.
    binom_coeff = binomial_coefficients(n_qubits)[:, None]

    p_outcome = (
        binom_coeff
        * (q_plot[None, :] ** outcomes[:, None])
        * ((1.0 - q_plot)[None, :] ** (n_qubits - outcomes)[:, None])
    )

    # Bayes estimator for each possible population-count outcome.
    denom = np.trapz(p_outcome * prior_css, phi_plot, axis=1)
    numer = np.trapz(p_outcome * (phi_plot * prior_css), phi_plot, axis=1)
    phi_est = numer / np.maximum(denom, 1e-300)

    # Sum over outcomes to get MSE(phi), then integrate over the prior.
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
    """Build the x-polarized CSS state in the symmetric Dicke basis."""
    # CSS amplitudes are square roots of normalized binomial coefficients.
    return np.sqrt(binomial_coefficients(n_qubits)) / (2.0 ** (n_qubits / 2.0))


def prepare_oqi_kernels(n_qubits, phi_plot, prior_plot):
    """Precompute phase-averaged kernels reused by OQI iteration."""
    m_vals = np.arange(n_qubits + 1, dtype=float) - n_qubits / 2.0
    delta_m = m_vals[:, None] - m_vals[None, :]

    # Phase factors connect Dicke-basis coherences to the prior moments.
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
    """Solve the regularized Sylvester equation for the OQI estimator."""
    # Diagonalize S so S L + L S = 2T becomes elementwise division.
    eigvals, eigvecs = np.linalg.eigh(s_matrix)
    t_tilde = eigvecs.conj().T @ t_matrix @ eigvecs

    denom = eigvals[:, None] + eigvals[None, :]
    l_tilde = np.zeros_like(t_tilde, dtype=complex)

    mask = denom > eps
    l_tilde[mask] = 2.0 * t_tilde[mask] / denom[mask]

    # Transform back and symmetrize to suppress numerical Hermiticity drift.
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
    # Build the quadrature grid and kernels for this prior width.
    phi_plot = make_phi_grid(delta_phi_value, num_points, min_span=min_span)
    prior_oqi = normalized_prior(phi_plot, delta_phi_value)

    # Kernel preparation is factored out because OQI iteration reuses it many times.
    m_vals, g0_minus, g1_minus, g0_plus, g1_plus = prepare_oqi_kernels(
        n_qubits,
        phi_plot,
        prior_oqi,
    )

    if psi_init is None:
        # Default initialization is the CSS state.
        psi = css_state_in_dicke_basis(n_qubits).astype(complex)
    else:
        # Warm starts from neighboring scan points can reduce iteration work.
        psi = np.asarray(psi_init, dtype=complex)
        psi /= np.linalg.norm(psi)

    previous_bmse = None

    for _ in range(max_iter):
        rho = np.outer(psi, psi.conj())

        # Solve for the optimal estimator L for the current probe state.
        s_matrix = rho * g0_minus
        t_matrix = rho * g1_minus
        l_matrix = solve_optimal_L(s_matrix, t_matrix)

        # Update the probe state by the lowest eigenvector of the OQI cost operator.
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
        # Recompute L after the state update before checking convergence.
        l_matrix = solve_optimal_L(s_matrix, t_matrix)
        bmse_iter = delta_phi_value ** 2 - np.real(np.trace(t_matrix @ l_matrix))

        if previous_bmse is not None and abs(bmse_iter - previous_bmse) < tol:
            break
        previous_bmse = bmse_iter

    # Diagonalizing L gives estimator outcomes and measurement vectors.
    estimator_values, measurement_vectors = np.linalg.eigh(l_matrix)

    # Evaluate outcome probabilities for every true phase grid point.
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
