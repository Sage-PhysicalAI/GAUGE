"""Evaluate the 3D trajectory of an object in contact with a slope."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from metrics import _outputs as outputs
except ModuleNotFoundError:  # Direct execution from the metrics directory.
    import _outputs as outputs

# Experiment settings
MATERIAL = "plastic"
TASK = "default"
TRIAL = "1"
ACTIVE_SIMULATORS = ("Newton", "IsaacSim", "Genesis")
OBJECT_KEY = "teh"

# Input paths
ROOT_DIR = outputs.PROJECT_ROOT
RESULTS_DIR = ROOT_DIR / "results"
REAL_DIR = ROOT_DIR / "data" / "rigid" / "slope contact" / "json" / MATERIAL
REAL_FILE_PATTERN = "*.json"
SIMULATOR_DIRS = {
    "Newton": RESULTS_DIR / "newton" / "slope contact" / MATERIAL / TASK,
    "IsaacSim": RESULTS_DIR / "isaacsim" / "slope contact" / MATERIAL / TASK,
    "Genesis": RESULTS_DIR / "genesis" / "slope contact" / MATERIAL / TASK,
}

# Output paths
OUTPUT_DIR = outputs.output_directory("slope contact", TRIAL, MATERIAL, TASK)

# Evaluation settings
CUTOFF_FRAMES = 10  # Use None for the shortest measured trajectory length.

# Plot settings
SIMULATOR_COLORS = {"Newton": "#2196F3", "IsaacSim": "#4CAF50", "Genesis": "#FF9800"}
PLOT_DPI = 300


# File selection
def list_json_files(directory: Path, pattern: str = "*.json") -> list[Path]:
    """List non-hidden files in this directory in filename order."""
    files = [
        path for path in directory.glob(pattern) if path.is_file() and not path.name.startswith(".")
    ]
    return sorted(files, key=lambda path: path.name)


def find_simulation_files() -> dict[str, Path]:
    """Select the same trial for all available simulators."""
    filename = f"{outputs.trial_id(TRIAL)}.json"
    selected = {}
    for name in ACTIVE_SIMULATORS:
        path = SIMULATOR_DIRS[name] / filename
        if not path.is_file():
            print(f"Skipping {name}: simulation file not found: {path}")
            continue
        selected[name] = path
        print(f"{name} input: {path}")
    if not selected:
        raise FileNotFoundError(
            f"No slope contact simulations for {MATERIAL} matching {filename} under {RESULTS_DIR}"
        )
    return selected


# Data loading
def find_real_json_files() -> list[Path]:
    files = list_json_files(REAL_DIR, REAL_FILE_PATTERN)
    if not files:
        raise FileNotFoundError(f"No real trajectory files found: {REAL_DIR}")
    return files


def load_json(file_path: Path) -> dict:
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_trajectory(file_path: Path) -> dict:
    coordinates = load_json(file_path)[OBJECT_KEY]
    return {axis: np.array(coordinates[axis], dtype=float) for axis in ("x", "y", "z")}


# Trajectory truncation and alignment
def trajectory_length(trajectory: dict) -> int:
    return min(len(trajectory["x"]), len(trajectory["y"]), len(trajectory["z"]))


def truncate_trajectory(trajectory: dict, target_length: int) -> dict:
    return {axis: values[:target_length] for axis, values in trajectory.items()}


def resolve_target_length(shortest_real_length: int, cutoff_frames: int | None) -> int:
    if cutoff_frames is None:
        return shortest_real_length

    if isinstance(cutoff_frames, bool) or not isinstance(cutoff_frames, (int, np.integer)):
        raise TypeError("CUTOFF_FRAMES must be None or a positive integer, e.g. 120.")

    if cutoff_frames < 1:
        raise ValueError("CUTOFF_FRAMES must be at least 1.")

    return min(int(cutoff_frames), shortest_real_length)


def interpolate_to_length(arr: np.ndarray, target_length: int) -> np.ndarray:
    source_length = len(arr)
    if source_length == target_length:
        return arr
    source_indices = np.linspace(0, source_length - 1, source_length)
    target_indices = np.linspace(0, source_length - 1, target_length)
    return np.interp(target_indices, source_indices, arr)


def align_trajectories(trajectories: list[dict], target_length: int) -> list[dict]:
    aligned = []
    for trajectory in trajectories:
        aligned.append(
            {
                axis: interpolate_to_length(values, target_length)
                for axis, values in trajectory.items()
            }
        )
    return aligned


def compute_mean_std(trajectories: list[dict]) -> tuple[dict, dict]:
    mean = {}
    std = {}
    for axis in ("x", "y", "z"):
        stack = np.stack([trajectory[axis] for trajectory in trajectories], axis=0)  # (N, T)
        mean[axis] = np.mean(stack, axis=0)
        std[axis] = np.std(stack, axis=0, ddof=0)
    return mean, std


# Trajectory errors
def trajectory_to_array(trajectory: dict) -> np.ndarray:
    length = trajectory_length(trajectory)
    return np.column_stack(
        (trajectory["x"][:length], trajectory["y"][:length], trajectory["z"][:length])
    )


def compute_trajectory_rmse(trajectory_a: dict, trajectory_b: dict) -> float:
    a = trajectory_to_array(trajectory_a)
    b = trajectory_to_array(trajectory_b)
    if a.shape != b.shape:
        raise ValueError(
            f"RMSE requires matching trajectory shapes; received {a.shape} and {b.shape}"
        )
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def compute_trajectory_dtw(trajectory_a: dict, trajectory_b: dict) -> tuple[float, float, int]:
    a = trajectory_to_array(trajectory_a)
    b = trajectory_to_array(trajectory_b)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        raise ValueError("DTW cannot be computed for an empty trajectory.")

    cost = np.full((n + 1, m + 1), np.inf, dtype=float)
    path_lengths = np.zeros((n + 1, m + 1), dtype=np.int32)
    cost[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            local_cost = np.linalg.norm(a[i - 1] - b[j - 1])
            candidates = (
                (cost[i - 1, j], path_lengths[i - 1, j]),
                (cost[i, j - 1], path_lengths[i, j - 1]),
                (cost[i - 1, j - 1], path_lengths[i - 1, j - 1]),
            )
            best_cost, best_length = min(candidates, key=lambda item: item[0])
            cost[i, j] = local_cost + best_cost
            path_lengths[i, j] = best_length + 1

    total_cost = float(cost[n, m])
    optimal_path_length = int(path_lengths[n, m])
    normalized_cost = total_cost / optimal_path_length
    return float(normalized_cost), total_cost, optimal_path_length


def compute_sample_stats(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Cannot compute statistics for empty data.")
    ddof = 1 if arr.size > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


# Evaluation entry point
def main() -> None:
    real_files = find_real_json_files()
    print(f"Number of real trajectory files: {len(real_files)}")
    raw_real = [load_trajectory(path) for path in real_files]
    simulation_files = find_simulation_files()
    raw_sim = [load_trajectory(path) for path in simulation_files.values()]

    # Truncation and alignment
    real_lengths = [trajectory_length(trajectory) for trajectory in raw_real]
    shortest_real_length = min(real_lengths)
    target_length = resolve_target_length(shortest_real_length, CUTOFF_FRAMES)

    print(f"Valid lengths of real trajectories: {real_lengths}")
    print(f"Shortest real trajectory length: {shortest_real_length} frames")

    if CUTOFF_FRAMES is None:
        print(f"Truncation mode: automatic; keeping the first {target_length} frames")
    elif CUTOFF_FRAMES > shortest_real_length:
        print(
            f"Truncation mode: requested cutoff at frame {CUTOFF_FRAMES}; "
            f"The requested cutoff exceeds the shortest real trajectory; keeping the first {target_length} frames"
        )
    else:
        print(
            f"Truncation mode: manual; truncating at frame {CUTOFF_FRAMES}; "
            f"keeping the first {target_length} frames"
        )

    clipped_real = [truncate_trajectory(trajectory, target_length) for trajectory in raw_real]
    clipped_sim = [
        truncate_trajectory(trajectory, min(trajectory_length(trajectory), target_length))
        for trajectory in raw_sim
    ]
    real_trajectories = align_trajectories(clipped_real, target_length)
    sim_trajectories = align_trajectories(clipped_sim, target_length)
    real_mean, real_std = compute_mean_std(real_trajectories)

    print(f"Frames in the mean real trajectory: {target_length}")

    # Compare each measured trajectory with the measured mean.
    real_rows = []
    sim_rows = []
    real_rmses = []
    real_dtws = []

    print("\nError of each real trajectory relative to the mean real trajectory (mm):")
    for file_path, trajectory in zip(real_files, real_trajectories):
        rmse = compute_trajectory_rmse(trajectory, real_mean)
        dtw_mean, dtw_total, path_length = compute_trajectory_dtw(trajectory, real_mean)
        real_rmses.append(rmse)
        real_dtws.append(dtw_mean)
        real_rows.append(
            {
                "trial": file_path.stem,
                "frames": target_length,
                **outputs.trajectory_scores(rmse, dtw_mean, dtw_total, path_length),
            }
        )
        print(
            f"  {file_path.name}: "
            f"RMSE={rmse:.4f}, "
            f"DTW={dtw_mean:.4f} "
            f"(cumulative cost={dtw_total:.4f}, path length={path_length})"
        )

    real_rmse_mean, real_rmse_std = compute_sample_stats(real_rmses)
    real_dtw_mean, real_dtw_std = compute_sample_stats(real_dtws)

    print(
        "\nReal-trajectory statistics relative to the mean trajectory (mean ± standard deviation):"
    )
    print(f"  RMSE: {real_rmse_mean:.4f} ± {real_rmse_std:.4f} mm")
    print(f"  DTW : {real_dtw_mean:.4f} ± {real_dtw_std:.4f} mm")

    # Compare simulated trajectories with the mean measured trajectory.
    print("\nError of each simulation trajectory relative to the mean real trajectory (mm):")
    for label, trajectory in zip(simulation_files, sim_trajectories, strict=True):
        rmse = compute_trajectory_rmse(trajectory, real_mean)
        dtw_mean, dtw_total, path_length = compute_trajectory_dtw(trajectory, real_mean)
        sim_rows.append(
            {
                "simulator": label,
                "frames": target_length,
                **outputs.trajectory_scores(rmse, dtw_mean, dtw_total, path_length),
            }
        )
        print(
            f"  {label}: RMSE={rmse:.4f}, "
            f"DTW={dtw_mean:.4f} "
            f"(cumulative cost={dtw_total:.4f}, path length={path_length})"
        )

    outputs.save_tables(
        OUTPUT_DIR,
        real_rows,
        sim_rows,
        {"rmse": real_rmse_mean, "dtw": real_dtw_mean},
        {"rmse": real_rmse_std, "dtw": real_dtw_std},
    )

    if outputs.SAVE_TRAJECTORY_PLOT:
        # Plot trajectories.
        fig, ax = plt.subplots(figsize=(12, 6))
        mean_x = real_mean["x"]
        mean_z = real_mean["z"]
        std_z = real_std["z"]

        ax.plot(
            mean_x,
            mean_z,
            "o-",
            color="red",
            linewidth=1.8,
            markersize=3,
            label="Real Mean",
            zorder=5,
        )

        ax.fill_between(
            mean_x, mean_z - std_z, mean_z + std_z, color="red", alpha=0.15, label="Real ±1σ (z)"
        )

        for label, trajectory in zip(simulation_files, sim_trajectories, strict=True):
            ax.plot(
                trajectory["x"],
                trajectory["z"],
                "o-",
                color=SIMULATOR_COLORS[label],
                linewidth=1.5,
                markersize=3,
                label=label,
                zorder=4,
            )
        ax.tick_params(axis="both", width=1.5)
        for spine in ax.spines.values():
            spine.set_linewidth(1.8)
        ax.set_xlabel("X  (mm)", fontsize=18, fontweight="bold")
        ax.set_ylabel("Z  (mm)", fontsize=18, fontweight="bold")
        ax.set_title("slope contact\n(X–Z plane)", fontsize=18, fontweight="bold")
        ax.legend(loc="best", fontsize=18, prop={"weight": "bold"})
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(OUTPUT_DIR / "trajectory_comparison.png", dpi=PLOT_DPI, bbox_inches="tight")
        print(f"\nPlot saved to: {OUTPUT_DIR / 'trajectory_comparison.png'}")
    print(
        f"position:{real_mean['x'][0] / 1000},{real_mean['y'][0] / 1000},{real_mean['z'][0] / 1000}"
    )
    print(f"position:{real_std['x'][0] / 1000},{real_std['y'][0] / 1000},{real_std['z'][0] / 1000}")
    if outputs.SAVE_TRAJECTORY_PLOT:
        plt.show()


if __name__ == "__main__":
    main()
