from pathlib import Path
import math

import matplotlib.pyplot as plt
import numpy as np

from common import DATA_DIR


EXPORT_EXCEL = False


def load_scalar(value):
    """Convert a zero-dimensional numpy value loaded from .npz into a Python scalar."""
    if np.ndim(value) == 0:
        return value.item()
    return value


def load_strategy_results(data_dir):
    """Load every strategy result file from data_dir and sort them by strategy_id."""
    strategy_results = []

    for data_path in sorted(Path(data_dir).glob("*.npz")):
        with np.load(data_path, allow_pickle=False) as data:
            strategy_results.append(
                {
                    "strategy_id": load_scalar(data["strategy_id"]),
                    "strategy_label": load_scalar(data["strategy_label"]),
                    "measurement_sizes": data["measurement_sizes"],
                    "control_phases_initial": data["control_phases_initial"],
                    "control_phases_opt": data["control_phases_opt"],
                    "delta_phi_target": float(load_scalar(data["delta_phi_target"])),
                    "phi_plot": data["phi_plot"],
                    "mse_phi": data["mse_phi"],
                    "bmse": float(load_scalar(data["bmse"])),
                    "delta_phi_scan": data["delta_phi_scan"],
                    "bmse_scan": data["bmse_scan"],
                    "bmse_ratio_scan": data["bmse_ratio_scan"],
                }
            )

    strategy_results.sort(key=lambda item: item["strategy_id"])
    return strategy_results


def line_style_for_strategy(strategy_id):
    """Return a line style that highlights CSS and OQI as dashed curves."""
    if "css" in strategy_id or "oqi" in strategy_id:
        return "--"
    return "-"


def save_plot_data_to_excel(strategy_results, data_dir):
    """Save the plotting data used by fig1 and fig2 into a single Excel workbook."""
    from openpyxl import Workbook

    workbook = Workbook()
    summary_sheet = workbook.active
    summary_sheet.title = "summary"
    summary_sheet.append(["strategy_id", "strategy_label", "delta_phi_target", "bmse"])

    fig1_sheet = workbook.create_sheet("fig1_data")
    fig1_sheet.append(["strategy_id", "strategy_label", "phi_plot", "rmse_over_2pi"])

    fig2_sheet = workbook.create_sheet("fig2_data")
    fig2_sheet.append(
        ["strategy_id", "strategy_label", "delta_phi_scan", "bmse_scan", "bmse_ratio_scan"]
    )

    for result in strategy_results:
        summary_sheet.append(
            [
                result["strategy_id"],
                result["strategy_label"],
                result["delta_phi_target"],
                result["bmse"],
            ]
        )

        rmse_over_2pi = np.sqrt(result["mse_phi"]) / (2.0 * math.pi)
        for phi_value, rmse_value in zip(result["phi_plot"], rmse_over_2pi):
            fig1_sheet.append(
                [
                    result["strategy_id"],
                    result["strategy_label"],
                    float(phi_value),
                    float(rmse_value),
                ]
            )

        for delta_phi_value, bmse_value, bmse_ratio_value in zip(
            result["delta_phi_scan"], result["bmse_scan"], result["bmse_ratio_scan"]
        ):
            fig2_sheet.append(
                [
                    result["strategy_id"],
                    result["strategy_label"],
                    float(delta_phi_value),
                    float(bmse_value),
                    float(bmse_ratio_value),
                ]
            )

    workbook.save(Path(data_dir) / "plot_data_export.xlsx")


def main():
    strategy_results = load_strategy_results(DATA_DIR)
    if not strategy_results:
        raise FileNotFoundError(f"No .npz files found in {DATA_DIR}")

    if EXPORT_EXCEL:
        save_plot_data_to_excel(strategy_results, DATA_DIR)

    plt.figure(figsize=(10, 5.8))
    for result in strategy_results:
        rmse_over_2pi = np.sqrt(result["mse_phi"]) / (2.0 * math.pi)
        plt.plot(
            result["phi_plot"],
            rmse_over_2pi,
            linewidth=2,
            linestyle=line_style_for_strategy(result["strategy_id"]),
            label=result["strategy_label"],
        )

    plt.xlim(-math.pi, math.pi)
    plt.xticks(
        [-math.pi, -math.pi / 2, 0, math.pi / 2, math.pi],
        [r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"],
    )
    plt.xlabel(r"True phase $\phi$")
    plt.ylabel(r"$\sqrt{\mathrm{MSE}(\phi)}/(2\pi)$")
    plt.title(r"N=21 strategy comparison at $\delta_\phi = 0.7$")
    plt.grid(alpha=0.3)
    plt.legend(ncol=2)
    plt.tight_layout()

    plt.figure(figsize=(10, 5.8))
    for result in strategy_results:
        plt.plot(
            result["delta_phi_scan"],
            result["bmse_ratio_scan"],
            linewidth=2,
            linestyle=line_style_for_strategy(result["strategy_id"]),
            label=result["strategy_label"],
        )
    ax = plt.gca()
    ax.set_xscale("log")
    ax.set_xlim(0.01, 5.0)
    ax.set_xticks([0.01, 0.05, 0.10, 0.50, 1.0, 5.0])
    ax.set_xticklabels(["0.01", "0.05", "0.10", "0.50", "1", "5"])
    plt.xlabel(r"$\delta_\phi$ (rad)")
    plt.ylabel(r"$\sqrt{\mathrm{BMSE}} / \delta_\phi$")
    plt.title(r"N=21 strategy comparison: $\sqrt{\mathrm{BMSE}} / \delta_\phi$")
    plt.grid(alpha=0.3)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
