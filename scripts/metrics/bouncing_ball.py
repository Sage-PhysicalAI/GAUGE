"""Evaluate the height trajectory of a bouncing ball."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from metrics import _outputs as outputs
except ModuleNotFoundError:  # Direct execution from the metrics directory.
    import _outputs as outputs

# Experiment settings
MATERIAL = "soft"
TASK = "default"
TRIAL = "1"
ACTIVE_SIMULATORS = ("Newton", "IsaacSim", "Genesis")
OBJECT_KEY = "ball"

# Input paths
ROOT_DIR = outputs.PROJECT_ROOT
RESULTS_DIR = ROOT_DIR / "results"
REAL_DIR = ROOT_DIR / "data" / "rigid" / "bouncing ball" / "json"
REAL_FILE_PATTERN = "*.json"
SIMULATOR_DIRS = {
    "Newton": RESULTS_DIR / "newton" / "bouncing ball" / MATERIAL / TASK,
    "IsaacSim": RESULTS_DIR / "isaacsim" / "bouncing ball" / MATERIAL / TASK,
    "Genesis": RESULTS_DIR / "genesis" / "bouncing ball" / MATERIAL / TASK,
}

# Output paths
OUTPUT_DIR = outputs.output_directory("bouncing ball", TRIAL, MATERIAL, TASK)

# Evaluation settings
CUTOFF_FRAMES = 18  # Use None for the shortest measured trajectory length.
DEFAULT_FPS = 30.0

# Plot settings
SIMULATOR_COLORS = {"Newton": "#2196F3", "IsaacSim": "#4CAF50", "Genesis": "#FF9800"}
PLOT_DPI = 150


# File selection
def list_json_files(directory: Path, pattern: str = "*.json") -> list[Path]:
    """List non-hidden files in this directory in filename order."""
    files = [
        path for path in directory.glob(pattern) if path.is_file() and not path.name.startswith(".")
    ]
    return sorted(files, key=lambda path: path.name)


def get_simulation_file(simulator: str) -> Path:
    """Return the JSON path for the configured trial."""
    return SIMULATOR_DIRS[simulator] / f"{outputs.trial_id(TRIAL)}.json"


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
    return {axis: np.asarray(coordinates[axis], dtype=float) for axis in ("x", "y", "z")}


# Trajectory truncation and alignment
def trajectory_length(trajectory: dict) -> int:
    return len(trajectory["z"])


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
    if source_length == 0:
        raise ValueError("Trajectory sequence must not be empty.")
    if target_length < 1:
        raise ValueError("target_length must be at least 1.")
    if source_length == target_length:
        return arr.copy()
    if source_length == 1:
        return np.full(target_length, arr[0], dtype=float)

    source_indices = np.linspace(0.0, 1.0, source_length)
    target_indices = np.linspace(0.0, 1.0, target_length)
    return np.interp(target_indices, source_indices, arr)


def align_z_trajectories(trajectories: list[dict], target_length: int) -> list[dict]:
    return [
        {"z": interpolate_to_length(trajectory["z"], target_length)} for trajectory in trajectories
    ]


def compute_z_mean_std(trajectories: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    if not trajectories:
        raise ValueError("Trajectory list must not be empty.")
    stack = np.stack([trajectory["z"] for trajectory in trajectories], axis=0)
    return np.mean(stack, axis=0), np.std(stack, axis=0, ddof=0)


# Height errors
def compute_z_rmse(trajectory: dict, reference_z: np.ndarray) -> float:
    z = np.asarray(trajectory["z"], dtype=float)
    reference_z = np.asarray(reference_z, dtype=float)
    if z.shape != reference_z.shape:
        raise ValueError("The two Z sequences must have the same length before computing RMSE.")
    return float(np.sqrt(np.mean((z - reference_z) ** 2)))


def compute_z_dtw(trajectory: dict, reference_z: np.ndarray) -> tuple[float, float, int]:
    a = np.asarray(trajectory["z"], dtype=float)
    b = np.asarray(reference_z, dtype=float)
    if len(a) == 0 or len(b) == 0:
        raise ValueError("DTW input sequence must not be empty.")

    n, m = len(a), len(b)
    cost = np.full((n + 1, m + 1), np.inf, dtype=float)
    path_lengths = np.zeros((n + 1, m + 1), dtype=np.int32)
    cost[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            candidates = (
                (cost[i - 1, j], path_lengths[i - 1, j]),
                (cost[i, j - 1], path_lengths[i, j - 1]),
                (cost[i - 1, j - 1], path_lengths[i - 1, j - 1]),
            )
            best_cost, best_length = min(candidates, key=lambda item: item[0])
            cost[i, j] = abs(a[i - 1] - b[j - 1]) + best_cost
            path_lengths[i, j] = best_length + 1

    total_cost = float(cost[n, m])
    optimal_path_length = int(path_lengths[n, m])
    normalized_cost = total_cost / optimal_path_length
    return float(normalized_cost), total_cost, optimal_path_length


def compute_sample_stats(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Statistics input must not be empty.")
    ddof = 1 if arr.size > 1 else 0
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


# Evaluation entry point
def main() -> None:
    real_files = find_real_json_files()
    print(f"Number of real trajectory files: {len(real_files)}")
    raw_real = [load_trajectory(path) for path in real_files]
    raw_sim = [load_trajectory(get_simulation_file(label)) for label in ACTIVE_SIMULATORS]

    # Truncation and alignment
    real_lengths = [trajectory_length(trajectory) for trajectory in raw_real]
    shortest_real_length = min(real_lengths)
    target_length = resolve_target_length(shortest_real_length, CUTOFF_FRAMES)

    print(f"Lengths of real Z sequences: {real_lengths}")
    print(f"Shortest real Z-series length: {shortest_real_length} frames")
    print(f"Frames used: {target_length} frames")

    clipped_real = [truncate_trajectory(trajectory, target_length) for trajectory in raw_real]
    clipped_sim = [
        truncate_trajectory(trajectory, min(trajectory_length(trajectory), target_length))
        for trajectory in raw_sim
    ]
    real_trajectories = align_z_trajectories(clipped_real, target_length)
    sim_trajectories = align_z_trajectories(clipped_sim, target_length)
    real_mean_z, real_std_z = compute_z_mean_std(real_trajectories)

    # Compare each measured trajectory with the measured mean.
    real_rows = []
    sim_rows = []
    real_rmses = []
    real_dtws = []

    print("\nError of each real trajectory relative to the mean real Z trajectory (mm):")
    for file_path, trajectory in zip(real_files, real_trajectories):
        rmse = compute_z_rmse(trajectory, real_mean_z)
        dtw_mean, dtw_total, path_length = compute_z_dtw(trajectory, real_mean_z)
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
            f"RMSE={rmse:.4f}, DTW={dtw_mean:.4f} "
            f"(cumulative cost={dtw_total:.4f}, path length={path_length})"
        )

    real_rmse_mean, real_rmse_std = compute_sample_stats(real_rmses)
    real_dtw_mean, real_dtw_std = compute_sample_stats(real_dtws)

    print(
        "\nReal-trajectory statistics relative to the mean Z trajectory (mean ± sample standard deviation):"
    )
    print(f"  RMSE: {real_rmse_mean:.4f} ± {real_rmse_std:.4f} mm")
    print(f"  DTW : {real_dtw_mean:.4f} ± {real_dtw_std:.4f} mm")

    # Compare simulated trajectories with the mean measured trajectory.
    print("\nError of each simulation trajectory relative to the mean real Z trajectory (mm):")
    for label, trajectory in zip(ACTIVE_SIMULATORS, sim_trajectories):
        rmse = compute_z_rmse(trajectory, real_mean_z)
        dtw_mean, dtw_total, path_length = compute_z_dtw(trajectory, real_mean_z)
        sim_rows.append(
            {
                "simulator": label,
                "frames": target_length,
                **outputs.trajectory_scores(rmse, dtw_mean, dtw_total, path_length),
            }
        )
        print(
            f"  {label}: RMSE={rmse:.4f}, DTW={dtw_mean:.4f} "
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
        frames = np.arange(1, target_length + 1) / DEFAULT_FPS
        fig, ax = plt.subplots(figsize=(6, 6))

        ax.plot(
            frames,
            real_mean_z,
            "o-",
            color="red",
            linewidth=1.8,
            markersize=3,
            label="Real Mean",
            zorder=5,
        )
        ax.fill_between(
            frames,
            real_mean_z - real_std_z,
            real_mean_z + real_std_z,
            color="red",
            alpha=0.15,
            label="Real ±1σ",
        )

        for label, trajectory in zip(ACTIVE_SIMULATORS, sim_trajectories):
            ax.plot(
                frames,
                trajectory["z"],
                "o-",
                color=SIMULATOR_COLORS[label],
                linewidth=1.5,
                markersize=3,
                label=label,
                zorder=4,
            )

        ax.set_xlabel("t (s)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Z (mm)", fontsize=12, fontweight="bold")
        ax.set_title("bouncing ball\n(Z-t)", fontsize=13, fontweight="bold")
        ax.legend(loc="best", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(OUTPUT_DIR / "trajectory_comparison.png", dpi=PLOT_DPI, bbox_inches="tight")
        print(f"\nPlot saved to: {OUTPUT_DIR / 'trajectory_comparison.png'}")
        plt.show()


if __name__ == "__main__":
    main()
