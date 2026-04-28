import numpy as np

from common import (
    DATA_DIR,
    compute_bmse_scan,
    format_phase,
    optimize_control_phases,
    save_strategy_data,
)


STRATEGY_ID = "adaptive_444222111"
STRATEGY_LABEL = "Adaptive 4+4+4+2+2+2+1+1+1"
MEASUREMENT_SIZES = np.array([4, 4, 4, 2, 2, 2, 1, 1, 1], dtype=float)
CONTROL_PHASES_INITIAL = np.zeros_like(MEASUREMENT_SIZES)
DELTA_PHI_TARGET = 0.7
DELTA_PHI_SCAN = np.linspace(1e-3, 5.0, 801)


def main():
    """Optimize, scan, and save this fixed adaptive strategy."""
    # Optimize fixed control phases at the target prior width.
    optimized = optimize_control_phases(
        MEASUREMENT_SIZES,
        CONTROL_PHASES_INITIAL,
        DELTA_PHI_TARGET,
        num_points_opt=401,
        num_points_final=3001,
        learning_rate=0.24,
        gradient_epsilon=1e-3,
        n_iterations=120,
        n_restarts=10,
        restart_noise=0.12,
        random_seed=7,
    )

    # Reuse the optimized phases for the full prior-width scan.
    bmse_scan, bmse_ratio_scan = compute_bmse_scan(
        MEASUREMENT_SIZES,
        optimized["control_phases_opt"],
        DELTA_PHI_SCAN,
        num_points=801,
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
    for phase_index, phase_value in enumerate(optimized["control_phases_opt"], start=1):
        print(f"Phi{phase_index} = {format_phase(phase_value)}")


if __name__ == "__main__":
    main()
