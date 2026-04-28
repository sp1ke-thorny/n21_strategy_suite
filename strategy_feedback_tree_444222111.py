import numpy as np

from common import (
    DATA_DIR,
    compute_tree_bmse_scan,
    optimize_tree_control_phases,
    save_strategy_data,
)


STRATEGY_ID = "feedback_tree_444222111"
STRATEGY_LABEL = "Feedback tree 4+4+4+2+2+2+1+1+1"
TREE_MEASUREMENT_SIZES = np.array([4, 4, 4, 2, 2, 2, 1, 1, 1], dtype=float)
# A full tree stores 1 + 2 + ... + 2**(num_steps - 1) control nodes.
TREE_CONTROL_PHASES_INITIAL = np.zeros(2 ** TREE_MEASUREMENT_SIZES.size - 1, dtype=float)
TREE_LEVEL_OFFSETS = 2 ** np.arange(TREE_MEASUREMENT_SIZES.size, dtype=int) - 1
DELTA_PHI_TARGET = 0.7
DELTA_PHI_SCAN = np.linspace(1e-3, 5.0, 801)#delta_phi scan resolution

TARGET_NUM_POINTS_OPT = 41#optimize grid
TARGET_NUM_POINTS_FINAL = 1001
TARGET_LEARNING_RATE = 0.24
TARGET_GRADIENT_EPSILON = 1e-3
TARGET_N_ITERATIONS = 15
TARGET_N_RESTARTS = 1
TARGET_RESTART_NOISE = 0.12
TARGET_RANDOM_SEED = 7
SCAN_NUM_POINTS = 601#phi_plot integrate
GRADIENT_METHOD = "analytic"
USE_ADAM = True

LEGACY_CONTROL_PHASES = np.array([], dtype=float)


def main():
    """Optimize, scan, and save the full feedback-tree strategy."""
    # Optimize all flattened tree node phases at the target prior width.
    optimized = optimize_tree_control_phases(
        TREE_MEASUREMENT_SIZES,
        TREE_CONTROL_PHASES_INITIAL,
        DELTA_PHI_TARGET,
        num_points_opt=TARGET_NUM_POINTS_OPT,
        num_points_final=TARGET_NUM_POINTS_FINAL,
        learning_rate=TARGET_LEARNING_RATE,
        gradient_epsilon=TARGET_GRADIENT_EPSILON,
        n_iterations=TARGET_N_ITERATIONS,
        n_restarts=TARGET_N_RESTARTS,
        restart_noise=TARGET_RESTART_NOISE,
        random_seed=TARGET_RANDOM_SEED,
        gradient_method=GRADIENT_METHOD,
        use_adam=USE_ADAM,
    )

    # Reuse the optimized tree phases for the full prior-width scan.
    bmse_scan, bmse_ratio_scan = compute_tree_bmse_scan(
        TREE_MEASUREMENT_SIZES,
        optimized["control_phases_opt"],
        DELTA_PHI_SCAN,
        num_points=SCAN_NUM_POINTS,
    )

    # Save both legacy linear fields and tree-specific metadata.
    output_path = DATA_DIR / f"{STRATEGY_ID}.npz"
    save_strategy_data(
        output_path,
        strategy_id=STRATEGY_ID,
        strategy_label=STRATEGY_LABEL,
        measurement_sizes=TREE_MEASUREMENT_SIZES,
        control_phases_initial=LEGACY_CONTROL_PHASES,
        control_phases_opt=LEGACY_CONTROL_PHASES,
        delta_phi_target=DELTA_PHI_TARGET,
        phi_plot=optimized["phi_plot"],
        mse_phi=optimized["mse_phi"],
        bmse=optimized["bmse"],
        delta_phi_scan=DELTA_PHI_SCAN,
        bmse_scan=bmse_scan,
        bmse_ratio_scan=bmse_ratio_scan,
        tree_control_phases_initial=TREE_CONTROL_PHASES_INITIAL,
        tree_control_phases_opt=optimized["control_phases_opt"],
        tree_level_offsets=TREE_LEVEL_OFFSETS,
    )

    print(f"Saved {output_path}")
    print(f"{STRATEGY_LABEL} optimized BMSE = {optimized['bmse']:.6f}")
    print(f"Tree phase count = {TREE_CONTROL_PHASES_INITIAL.size}")
    print(f"Tree levels = {TREE_MEASUREMENT_SIZES.size}")


if __name__ == "__main__":
    main()
