from pathlib import Path

import numpy as np

from common import (
    DATA_DIR,
    compute_bmse_scan,
    format_phase,
    optimize_control_phases,
    save_strategy_data,
)


STRATEGY_ID = "single_n21"
STRATEGY_LABEL = "Single 21-qubit GHZ"
MEASUREMENT_SIZES = np.array([21], dtype=float)
CONTROL_PHASES_INITIAL = np.array([0.0], dtype=float)
DELTA_PHI_TARGET = 0.7
DELTA_PHI_SCAN = np.linspace(1e-3, 5.0, 1201)


def main():
    """Optimize, scan, and save the single-GHZ baseline."""
    # Optimize the single control phase at the target prior width.
    optimized = optimize_control_phases(
        MEASUREMENT_SIZES,
        CONTROL_PHASES_INITIAL,
        DELTA_PHI_TARGET,
        num_points_opt=801,
        num_points_final=3001,
        learning_rate=0.24,
        gradient_epsilon=1e-3,
        n_iterations=120,
        n_restarts=10,
        restart_noise=0.10,
        random_seed=7,
    )

    # Reuse the optimized phase for the full prior-width scan.
    bmse_scan, bmse_ratio_scan = compute_bmse_scan(
        MEASUREMENT_SIZES,
        optimized["control_phases_opt"],
        DELTA_PHI_SCAN,
        num_points=1001,
    )

    # Persist the shared schema consumed by the plotting script.
    output_path = DATA_DIR / f"{STRATEGY_ID}.npz"
    save_strategy_data(
        output_path,
        strategy_id=STRATEGY_ID,
        strategy_label=STRATEGY_LABEL,
        measurement_sizes=MEASUREMENT_SIZES,
        control_phases_initial=CONTROL_PHASES_INITIAL,
        control_phases_opt=optimized["control_phases_opt"],
        delta_phi_target=DELTA_PHI_TARGET,
        phi_plot=optimized["phi_plot"],
        mse_phi=optimized["mse_phi"],
        bmse=optimized["bmse"],
        delta_phi_scan=DELTA_PHI_SCAN,
        bmse_scan=bmse_scan,
        bmse_ratio_scan=bmse_ratio_scan,
    )

    print(f"Saved {output_path}")
    print(f"{STRATEGY_LABEL} optimized BMSE = {optimized['bmse']:.6f}")
    print(f"Phi1 = {format_phase(optimized['control_phases_opt'][0])}")


if __name__ == "__main__":
    main()
