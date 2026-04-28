import numpy as np

from common import DATA_DIR, compute_css_scheme, save_strategy_data


STRATEGY_ID = "css_n21"
STRATEGY_LABEL = "21-qubit CSS (finite N)"
N = 21
MEASUREMENT_SIZES = np.array([N], dtype=float)
CONTROL_PHASES_INITIAL = np.array([], dtype=float)
CONTROL_PHASES_OPT = np.array([], dtype=float)
DELTA_PHI_TARGET = 0.7
DELTA_PHI_SCAN = np.linspace(1e-3, 5.0, 801)


def main():
    """Evaluate, scan, and save the finite-N CSS baseline."""
    # Evaluate the target prior width for fig1 and the summary BMSE.
    final_result = compute_css_scheme(N, DELTA_PHI_TARGET, num_points=801)

    # Recompute the CSS benchmark independently at each scan width.
    bmse_scan = np.empty_like(DELTA_PHI_SCAN)
    for scan_index, delta_phi_value in enumerate(DELTA_PHI_SCAN):
        bmse_scan[scan_index] = compute_css_scheme(N, delta_phi_value, num_points=801)["bmse"]
    bmse_ratio_scan = np.sqrt(bmse_scan) / DELTA_PHI_SCAN

    # Persist the shared schema consumed by the plotting script.
    output_path = DATA_DIR / f"{STRATEGY_ID}.npz"
    save_strategy_data(
        output_path,
        strategy_id=STRATEGY_ID,
        strategy_label=STRATEGY_LABEL,
        measurement_sizes=MEASUREMENT_SIZES,
        control_phases_initial=CONTROL_PHASES_INITIAL,
        control_phases_opt=CONTROL_PHASES_OPT,
        delta_phi_target=DELTA_PHI_TARGET,
        phi_plot=final_result["phi_plot"],
        mse_phi=final_result["mse_phi"],
        bmse=final_result["bmse"],
        delta_phi_scan=DELTA_PHI_SCAN,
        bmse_scan=bmse_scan,
        bmse_ratio_scan=bmse_ratio_scan,
    )

    print(f"Saved {output_path}")
    print(f"{STRATEGY_LABEL} BMSE = {final_result['bmse']:.6f}")


if __name__ == "__main__":
    main()
