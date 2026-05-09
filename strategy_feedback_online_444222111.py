import numpy as np

from common import (
    DATA_DIR,
    compute_feedback_average_bmse,
    compute_scheme,
    compute_feedback_trajectory_bmse_scan,
    format_phase,
    save_strategy_data,
)


STRATEGY_ID = "feedback_online_444222111"
STRATEGY_LABEL = "Online feedback 4+4+4+2+2+2+1+1+1"
MEASUREMENT_SIZES = np.array([4,4,4,2,2,2,1,1,1], dtype=float)
CONTROL_PHASES_INITIAL = np.array([0.0], dtype=float)
DELTA_PHI_TARGET = 0.7
DELTA_PHI_SCAN = np.linspace(1e-3, 5.0, 201)

TARGET_NUM_POINTS = 801
TARGET_NUM_POINTS_FINAL = 3001
SCAN_NUM_POINTS = 801
RANDOM_SEED = 12345
NUM_TRAJECTORIES = 10000
USE_FIXED_PHI_NODES = False
NUM_PHI_NODES = 10000
SCAN_N_JOBS = 8


def format_outcome(value):
    """Convert +/-1 measurement outcomes into compact +/- labels for printing."""
    return "+" if value > 0.0 else "-"


def main():
    """Simulate, scan, and save the online feedback strategy."""
    # Estimate empirical BMSE at the target prior width and keep one representative trajectory.
    average_target = compute_feedback_average_bmse(
        MEASUREMENT_SIZES,
        DELTA_PHI_TARGET,
        num_points=TARGET_NUM_POINTS,
        random_seed=RANDOM_SEED,
        initial_control_phase=CONTROL_PHASES_INITIAL[0],
        num_trajectories=NUM_TRAJECTORIES,
        use_fixed_phi_nodes=USE_FIXED_PHI_NODES,
        num_phi_nodes=NUM_PHI_NODES,
    )
    simulated = average_target["representative_result"]

    # Convert the representative online phases into the fixed-schema fig1 curve.
    final_result = compute_scheme(
        MEASUREMENT_SIZES,
        simulated["control_phases_opt"],
        DELTA_PHI_TARGET,
        num_points=TARGET_NUM_POINTS_FINAL,
    )

    # Run the online Monte Carlo independently across the prior-width scan.
    scan_result = compute_feedback_trajectory_bmse_scan(
        MEASUREMENT_SIZES,
        DELTA_PHI_SCAN,
        num_points=SCAN_NUM_POINTS,
        random_seed=RANDOM_SEED,
        initial_control_phase=CONTROL_PHASES_INITIAL[0],
        num_trajectories=NUM_TRAJECTORIES,
        use_fixed_phi_nodes=USE_FIXED_PHI_NODES,
        num_phi_nodes=NUM_PHI_NODES,
        n_jobs=SCAN_N_JOBS,
    )

    # Persist the shared schema consumed by the plotting script.
    output_path = DATA_DIR / f"{STRATEGY_ID}.npz"
    save_strategy_data(
        output_path,
        strategy_id=STRATEGY_ID,
        strategy_label=STRATEGY_LABEL,
        measurement_sizes=MEASUREMENT_SIZES,
        control_phases_initial=CONTROL_PHASES_INITIAL,
        control_phases_opt=simulated["control_phases_opt"],
        delta_phi_target=DELTA_PHI_TARGET,
        phi_plot=final_result["phi_plot"],
        mse_phi=final_result["mse_phi"],
        bmse=average_target["bmse"],
        delta_phi_scan=DELTA_PHI_SCAN,
        bmse_scan=scan_result["bmse_scan"],
        bmse_ratio_scan=scan_result["bmse_ratio_scan"],
    )

    print(f"Saved {output_path}")
    print(f"{STRATEGY_LABEL} averaged BMSE = {average_target['bmse']:.6f}")
    if USE_FIXED_PHI_NODES:
        print(
            f"Averaged over {NUM_PHI_NODES} fixed phi nodes x "
            f"{NUM_TRAJECTORIES // NUM_PHI_NODES} outcome trajectories "
            f"at delta_phi = {DELTA_PHI_TARGET:.3f}"
        )
    else:
        print(f"Averaged over {NUM_TRAJECTORIES} trajectories at delta_phi = {DELTA_PHI_TARGET:.3f}")
    print(f"Sampled phi_true = {format_phase(simulated['phi_true'])}")
    print("Outcomes = " + "".join(format_outcome(value) for value in simulated["outcomes"]))
    print(f"Final phi_est = {format_phase(simulated['phi_estimates'][-1])}")
    for phase_index, phase_value in enumerate(simulated["control_phases_opt"], start=1):
        print(f"Phi{phase_index} = {format_phase(phase_value)}")


if __name__ == "__main__":
    main()
