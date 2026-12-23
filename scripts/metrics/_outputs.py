"""Shared export settings and tables for the GAUGE evaluation scripts."""

import csv
from itertools import zip_longest
from pathlib import Path

import numpy as np

# All metric scripts live in <project>/code/metrics, regardless of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Standard files. These switches never gate the computation or console report.
SAVE_METRICS = True
SAVE_REAL_STATISTICS = True
SAVE_TRAJECTORY_PLOT = True
SAVE_FRAME_ERROR = True
SAVE_SPATIAL_ERROR = True

# Optional diagnostics. DTW computation is configured in each evaluation script.
SAVE_MARKER_BINDING = False
SAVE_INTERMEDIATE_DATA = False
SAVE_DTW_DETAILS = False
SAVE_ERROR_PLOTS = False
SAVE_ANIMATION = False


def trial_id(trial: str | int | None) -> str:
    """Use trial 1 for legacy configurations that leave the trial unspecified."""
    return "1" if trial is None else str(trial)


def output_directory(task: str, trial: str | int | None = None, *groups: str) -> Path:
    """Keep different materials, subtasks and trials in separate directories."""
    return PROJECT_ROOT.joinpath("benchmark", task, *groups, trial_id(trial))


def save_csv(path: Path, rows: list[dict]) -> None:
    """Preserve column order across heterogeneous rows and leave missing cells blank."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: (
                        None
                        if isinstance(value, (float, np.floating)) and not np.isfinite(value)
                        else value
                    )
                    for key, value in row.items()
                }
            )


def save_tables(directory, real_rows, sim_rows, mean, std):
    """Use the task's own summaries, including its choice of standard deviation."""
    if SAVE_METRICS:
        summary = []
        if real_rows:
            summary.extend(
                [
                    {"simulator": "Real Mean", **mean, "trajectory_count": len(real_rows)},
                    {"simulator": "Real Std", **std},
                ]
            )
        save_csv(directory / "metrics.csv", [*summary, *sim_rows])
    if SAVE_REAL_STATISTICS:
        save_csv(directory / "real_statistics.csv", real_rows)


def trajectory_scores(rmse, dtw, total, path_length):
    return {"rmse": rmse, "dtw": dtw, "dtw_distance": total, "path_length": path_length}


def _comparison_table(path, index_name, mean, std, simulations):
    # Each simulator was aligned independently with the reference. Keep all frames.
    columns = ["real_mean", "real_std", *simulations]
    rows = [
        {index_name: i, **dict(zip(columns, values, strict=True))}
        for i, values in enumerate(zip_longest(mean, std, *simulations.values()))
    ]
    save_csv(path, rows)


def _save_deformation_tables(directory, results, baseline, spatial, summary_rows):
    """Combine aligned error vectors without changing the evaluation or its baseline."""
    stats = baseline["statistics"]
    real_rows = [
        {"trial": row["trajectory"], **{k: v for k, v in row.items() if k != "trajectory"}}
        for row in baseline["rows"]
    ]
    # The console uses the original, longer statistic names.
    keys = {
        "rmse": "rmse_vector_norm",
        "mean_norm": "mean_vector_norm",
        "dtw": "dtw_mean_vector_norm",
        "dtw_rmse": "dtw_rmse_vector_norm",
        "dtw_warp_amount": "dtw_warp_amount",
    }
    for group in results[0][1]["group_metrics"]:
        keys[f"{group}_rmse"] = f"{group}_rmse_vector_norm"
        keys[f"{group}_dtw"] = f"{group}_dtw_vector_norm"
    mean = {k: stats[f"{v}_mean"] for k, v in keys.items() if f"{v}_mean" in stats}
    std = {k: stats[f"{v}_std"] for k, v in keys.items() if f"{v}_std" in stats}
    mean.update(
        rmse_min=stats["rmse_vector_norm_min"],
        rmse_max=stats["rmse_vector_norm_max"],
        reference_mode=stats["reference_mode"],
        frames=stats["frames"],
    )
    sim_rows = [
        {**row, "frames": len(metrics["frame_vector_norm"])}
        for row, (_, metrics) in zip(summary_rows, results, strict=True)
    ]
    save_tables(directory, real_rows, sim_rows, mean, std)

    if SAVE_FRAME_ERROR:
        _comparison_table(
            directory / "frame_error.csv",
            "frame",
            baseline["frame_vector_norm_mean"],
            baseline["frame_vector_norm_std"],
            {label: metrics["frame_vector_norm"] for label, metrics in results},
        )
    if SAVE_SPATIAL_ERROR:
        _comparison_table(
            directory / f"{spatial}_error.csv",
            f"{spatial}_index",
            baseline[f"{spatial}_rmse_mean"],
            baseline[f"{spatial}_rmse_std"],
            {label: metrics[f"{spatial}_rmse"] for label, metrics in results},
        )


def save_intermediate(directory, results, baseline, stacked, mean_result, quantity, spatial):
    """Store reference data once, plus each simulator's aligned values and errors."""
    arrays = {
        f"real_all_{quantity}": stacked,
        f"real_mean_{quantity}": mean_result["mean"],
        f"real_std_{quantity}": mean_result["std"],
        "trials": [row["trajectory"] for row in baseline["rows"]],
    }
    for label, metrics in results:
        prefix = label.lower()
        arrays[f"{prefix}_{quantity}"] = metrics["_aligned_sim_trajectory"]
        arrays[f"{prefix}_difference"] = metrics["difference"]
        arrays[f"{prefix}_{spatial}_mae"] = metrics[f"{spatial}_mae"]
        for group, values in metrics["group_metrics"].items():
            arrays[f"{prefix}_{group}_frame_vector_norm"] = values["frame_vector_norm"]
    np.savez_compressed(directory / "intermediate.npz", **arrays)


def save_dtw_details(directory, label, metrics):
    prefix = label.lower()
    dtw = metrics["dtw"]

    np.save(directory / f"{prefix}_dtw_path.npy", dtw["path"])

    np.save(directory / (f"{prefix}_dtw_aligned_difference.npy"), dtw["aligned_difference"])

    path_rows = []

    for step_index in range(dtw["path_length"]):
        path_rows.append(
            {
                "step": step_index,
                "sim_frame": int(dtw["path"][step_index, 0]),
                "real_frame": int(dtw["path"][step_index, 1]),
                "vector_norm": float(dtw["dtw_frame_vector_norm"][step_index]),
            }
        )

    save_csv(directory / f"{prefix}_dtw_path.csv", path_rows)

    summary_row = {
        "simulator": label,
        "rmse": float(metrics["rmse_vector_norm"]),
        "mean_norm": float(metrics["mean_vector_norm"]),
        "dtw": float(dtw["dtw_mean_vector_norm"]),
        "dtw_rmse": float(dtw["dtw_rmse_vector_norm"]),
        "dtw_distance": float(dtw["dtw_distance"]),
        "path_length": int(dtw["path_length"]),
        "dtw_warp_amount": float(dtw["dtw_warp_amount"]),
        "dtw_mean_time_shift": float(dtw["dtw_mean_time_shift"]),
        "dtw_max_time_shift": float(dtw["dtw_max_time_shift"]),
        "local_cost_mode": dtw["dtw_local_cost_mode"],
        "band_ratio": ("" if dtw["dtw_band_ratio"] is None else dtw["dtw_band_ratio"]),
    }

    for group_name, group_result in dtw["group_dtw"].items():
        summary_row[f"{group_name}_dtw"] = float(group_result["dtw_mean_vector_norm"])
        summary_row[f"{group_name}_dtw_rmse"] = float(group_result["dtw_rmse_vector_norm"])

    save_csv(directory / f"{prefix}_dtw_summary.csv", [summary_row])


def report_deformation(directory, results, real_baseline, spatial):
    rows = []

    for label, metrics in results:
        row = {
            "simulator": label,
            "rmse": float(metrics["rmse_vector_norm"]),
            "mean_norm": float(metrics["mean_vector_norm"]),
        }

        if "dtw" in metrics:
            dtw = metrics["dtw"]
            row["dtw"] = float(dtw["dtw_mean_vector_norm"])
            row["dtw_rmse"] = float(dtw["dtw_rmse_vector_norm"])
            row["dtw_distance"] = float(dtw["dtw_distance"])
            row["path_length"] = int(dtw["path_length"])
            row["dtw_warp_amount"] = float(dtw["dtw_warp_amount"])
            row["dtw_mean_time_shift"] = float(dtw["dtw_mean_time_shift"])

        for group_name, group_result in metrics["group_metrics"].items():
            row[f"{group_name}_rmse"] = float(group_result["rmse_vector_norm"])

        if "dtw" in metrics:
            for group_name, group_result in metrics["dtw"]["group_dtw"].items():
                row[f"{group_name}_dtw"] = float(group_result["dtw_mean_vector_norm"])

        rows.append(row)

    _save_deformation_tables(directory, results, real_baseline, spatial, rows)

    statistics = real_baseline["statistics"]

    baseline_row = {
        "simulator": "RealTrajectories(baseline mean)",
        "rmse": statistics["rmse_vector_norm_mean"],
        "mean_norm": statistics["mean_vector_norm_mean"],
        "rmse_std_across_trajectories": statistics["rmse_vector_norm_std"],
        "rmse_min": statistics["rmse_vector_norm_min"],
        "rmse_max": statistics["rmse_vector_norm_max"],
        "trajectory_count": statistics["trajectory_count"],
        "reference_mode": statistics["reference_mode"],
    }

    if "dtw_mean_vector_norm_mean" in statistics:
        baseline_row["dtw"] = statistics["dtw_mean_vector_norm_mean"]
        baseline_row["dtw_std_across_trajectories"] = statistics["dtw_mean_vector_norm_std"]
        baseline_row["dtw_rmse"] = statistics["dtw_rmse_vector_norm_mean"]

    for group_name in results[0][1]["group_metrics"]:
        key = f"{group_name}_rmse_vector_norm_mean"

        if key not in statistics:
            continue

        baseline_row[f"{group_name}_rmse"] = statistics[key]
        baseline_row[f"{group_name}_rmse_std_across_trajectories"] = statistics[
            f"{group_name}_rmse_vector_norm_std"
        ]

    rows.append(baseline_row)

    print("\nFinal summary (C-1 vector-norm method)")
    print("=" * 120)

    headers = list(dict.fromkeys(key for row in rows for key in row))

    print(" | ".join(headers))

    print("-" * 120)

    for row in rows:
        values = []

        for header in headers:
            value = row.get(header, "")

            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.10f}")
            else:
                values.append(str(value))

        print(" | ".join(values))
