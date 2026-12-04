"""
Paper figures and summary tables from the per-sample prediction CSVs of scripts/evaluate.py.

Produces (into <results>/figures/):
    boxplots1.pdf        Experiment 1: location and strength error, proposed vs. baseline, 64 channels
    boxplots2.pdf        Experiment 2: location and strength error vs. channel count, proposed only
    summary_exp1.csv     median and IQR per model and geometry
    summary_exp2.csv     median and IQR per channel range and geometry

Usage: python scripts/make_figures.py [--results results]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

GEOMETRIES = ("Spiral", "Random", "Grid")

# --- Prediction files relative to --results (naming of scripts/evaluate.py) --- #
EXP1 = {
    "Proposed": {
        "Spiral": "exp1_fixed64/predictions/predictions_spiral_64.csv",
        "Random": "exp1_fixed64/predictions/predictions_random_64.csv",
        "Grid":   "exp1_fixed64/predictions/predictions_grid_64.csv",
    },
    "Baseline": {
        "Spiral": "baseline_fixed64/predictions/predictions_spiral_64.csv",
        "Random": "baseline_fixed64/predictions/predictions_random_64.csv",
        "Grid":   "baseline_fixed64/predictions/predictions_grid_64.csv",
    },
}
EXP2 = {
    channels: {
        geometry: f"exp2_variable32-64/predictions/predictions_{geometry.lower()}_{channels}.csv"
        for geometry in GEOMETRIES
    }
    for channels in ("16-31", "32-64", "65-128")
}

# --- Colors: proposed model green, baseline tan, channel ranges as green tints --- #
PROPOSED = "#93C47D"
BASELINE = "#D9941F"
RAMP     = ("#D4E7CB", "#B3D6A4", PROPOSED)

METRICS = (
    ("loc_error_cm", "Location Error (cm)"),
    ("str_error_dB", "Strength Error (dB)"),
)


# --- Utility function to load all prediction CSVs of one experiment into one DataFrame --- #
def load(results_root, paths, group_key):
    frames = []
    for group, geometries in paths.items():
        for geometry, rel_path in geometries.items():
            df = pd.read_csv(os.path.join(results_root, rel_path))
            if "str_error_dB" not in df.columns:  # baseline predictions do not contain it
                df["str_error_dB"] = 10 * np.log10(df["pred_str"] / df["true_str"])
            df["str_error_dB"] = df["str_error_dB"].abs()
            df[group_key] = group
            df["Geometry"] = geometry
            frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["loc_error_cm"] = data["loc_error"] * 100
    return data


# --- Utility function to compute median and IQR per group and geometry --- #
def summarize(data, group_key):
    grouped = data.groupby([group_key, "Geometry"], sort=False)
    rows = []
    for (group, geometry), df in grouped:
        row = {group_key: group, "Geometry": geometry}
        for metric, _ in METRICS:
            q1, median, q3 = df[metric].quantile([0.25, 0.5, 0.75])
            row[f"{metric}_median"] = median
            row[f"{metric}_iqr"] = q3 - q1
        rows.append(row)
    return pd.DataFrame(rows)


# --- Utility function to draw location and strength boxplots side by side --- #
def boxplot_figure(data, group_key, palette, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), layout="constrained")
    for ax, (metric, ylabel) in zip(axes, METRICS):
        sns.boxplot(data=data, x="Geometry", y=metric, hue=group_key,
                    order=GEOMETRIES, hue_order=list(palette), palette=palette,
                    showfliers=False, whis=1.5, linewidth=0.7, linecolor="black", ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linewidth=0.4, alpha=0.4)
        ax.set_axisbelow(True)
        ax.get_legend().remove()

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="black", linewidth=0.5)
               for color in palette.values()]
    fig.legend(handles, list(palette), loc="outside upper center", ncol=len(palette), frameon=False)
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results", help="Root directory of the experiment results")
    args = parser.parse_args()

    figures_dir = os.path.join(args.results, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    # --- Experiment 1: geometry generalization, proposed vs. baseline --- #
    exp1 = load(args.results, EXP1, "Model")
    boxplot_figure(exp1, "Model", {"Proposed": PROPOSED, "Baseline": BASELINE},
                   os.path.join(figures_dir, "boxplots1.pdf"))
    summarize(exp1, "Model").to_csv(os.path.join(figures_dir, "summary_exp1.csv"), index=False)

    # --- Experiment 2: channel count generalization, proposed only --- #
    exp2 = load(args.results, EXP2, "Channels")
    boxplot_figure(exp2, "Channels", dict(zip(EXP2, RAMP)),
                   os.path.join(figures_dir, "boxplots2.pdf"))
    summarize(exp2, "Channels").to_csv(os.path.join(figures_dir, "summary_exp2.csv"), index=False)

    print(f"Figures and summary tables written to {figures_dir}")
