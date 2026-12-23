"""Evaluate pendulum position, energy change, and period."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from metrics import _outputs as outputs
except ModuleNotFoundError:  # Direct execution from the metrics directory.
    import _outputs as outputs

# Experiment settings
MATERIAL = "metal"
TASK = "default"
TRIAL = "1"
ACTIVE_SIMULATORS = ("Newton", "IsaacSim", "Genesis")
OBJECT_KEY = "ball"

# Input paths
ROOT_DIR = outputs.PROJECT_ROOT
RESULTS_DIR = ROOT_DIR / "results"
REAL_DIR = ROOT_DIR / "data" / "rigid" / "pendulum" / "json"
REAL_FILE_PATTERN = "*.json"
SIMULATOR_DIRS = {
    "Newton": RESULTS_DIR / "newton" / "pendulum" / MATERIAL / TASK,
    "IsaacSim": RESULTS_DIR / "isaacsim" / "pendulum" / MATERIAL / TASK,
    "Genesis": RESULTS_DIR / "genesis" / "pendulum" / MATERIAL / TASK,
}

# Output paths
OUTPUT_DIR = outputs.output_directory("pendulum", TRIAL, MATERIAL, TASK)

# Evaluation settings
CUTOFF_FRAMES = 300  # Use None for the shortest measured trajectory length.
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
    return {axis: np.array(coordinates[axis], dtype=float) for axis in ("x", "y", "z")}


# Trajectory truncation and alignment
def trajectory_length(trajectory: dict) -> int:
    return min(len(trajectory["x"]), len(trajectory["y"]), len(trajectory["z"]))


def truncate_trajectory(trajectory: dict, target_length: int) -> dict:
    return {axis: values[:target_length] for axis, values in trajectory.items()}


def resolve_target_length(shortest_real_length: int, cutoff_frames: int | None) -> int:
    if cutoff_frames is None:
        return shortest_real_length

    return min(cutoff_frames, shortest_real_length)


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


# Position, energy, and period
def avg_euclidean_error(sim: dict, real: dict) -> float:
    distances = np.sqrt(
        (sim["x"] - real["x"]) ** 2 + (sim["y"] - real["y"]) ** 2 + (sim["z"] - real["z"]) ** 2
    )

    return float(np.mean(distances))


def calculate_energy_change(trajectory: dict, fps: float = DEFAULT_FPS, g: float = 9810) -> float:
    x = trajectory["x"]
    z = trajectory["z"]
    dt = 1 / fps
    vx = np.gradient(x, dt)
    vz = np.gradient(z, dt)
    speed_squared = vx**2 + vz**2
    height = z - np.min(z)
    energy = g * height + 0.5 * speed_squared
    initial_energy = energy[0]
    final_energy = energy[-1]

    return float((initial_energy - final_energy) / initial_energy)


def calculate_period_z(trajectory: dict, fps: float = DEFAULT_FPS) -> float:
    z = trajectory["z"].copy()
    z = z - np.mean(z)
    peaks = []

    for i in range(1, len(z) - 1):
        if z[i] > z[i - 1] and z[i] > z[i + 1]:
            peaks.append(i)

    if len(peaks) < 2:
        return np.nan

    peaks = np.array(peaks)
    half_period = np.mean(np.diff(peaks)) / fps
    period = 2 * half_period

    return float(period)


# Height over time
def plot_real_vs_simulation_z_t(
    real_trajectory: dict,
    sim_trajectories: list[dict],
    sim_labels: tuple[str, ...],
    output_path: Path,
    fps: float = DEFAULT_FPS,
) -> Path:
    if fps <= 0:
        raise ValueError("FPS must be greater than 0")

    if real_trajectory is None or "z" not in real_trajectory:
        raise ValueError("No real trajectories are available for the z-t plot")

    real_z = np.asarray(real_trajectory["z"], dtype=float)
    real_time = np.arange(len(real_z), dtype=float) / fps
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(real_time, real_z, linewidth=1.8, color="r", label="Real sample")

    for label, trajectory in zip(sim_labels, sim_trajectories):
        sim_z = np.asarray(trajectory["z"], dtype=float)
        sim_time = np.arange(len(sim_z), dtype=float) / fps

        ax.plot(sim_time, sim_z, linewidth=1.5, color=SIMULATOR_COLORS.get(label), label=label)
    ax.set_xlabel("t (s)", fontweight="bold")
    ax.set_ylabel("z (mm)", fontweight="bold")
    ax.set_title("Pendulum\n(z-t)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    output_path = Path(output_path).absolute()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.show()
    return output_path


# Evaluation entry point
def main() -> None:
    real_files = find_real_json_files()
    raw_real = [load_trajectory(path) for path in real_files]
    print("Real:", len(raw_real))
    raw_sim = [load_trajectory(get_simulation_file(label)) for label in ACTIVE_SIMULATORS]

    # Truncation and alignment
    real_lengths = [trajectory_length(trajectory) for trajectory in raw_real]
    shortest_real_length = min(real_lengths)
    target_length = resolve_target_length(shortest_real_length, CUTOFF_FRAMES)
    print("Frames:", target_length)

    clipped_real = [truncate_trajectory(trajectory, target_length) for trajectory in raw_real]
    clipped_sim = [
        truncate_trajectory(trajectory, min(trajectory_length(trajectory), target_length))
        for trajectory in raw_sim
    ]
    real_trajectories = align_trajectories(clipped_real, target_length)
    sim_trajectories = align_trajectories(clipped_sim, target_length)
    real_mean, _ = compute_mean_std(real_trajectories)

    # Position, energy, and period
    sim_scores = {
        label: {"simulator": label, "frames": target_length} for label in ACTIVE_SIMULATORS
    }
    print("\nPosition Error(mm)")
    for label, trajectory in zip(ACTIVE_SIMULATORS, sim_trajectories):
        error = avg_euclidean_error(trajectory, real_mean)
        sim_scores[label]["position_error_mm"] = error
        print(label, ":", f"{error:.4f}")

    print("\nNormalized Energy Change")
    for label, trajectory in zip(ACTIVE_SIMULATORS, sim_trajectories):
        energy_change = calculate_energy_change(trajectory)
        sim_scores[label]["normalized_energy_change"] = energy_change
        print(label, ":", f"{energy_change:.6f}")

    print("\nPeriod based on z(s)")
    real_periods = np.array([calculate_period_z(trajectory) for trajectory in real_trajectories])
    print("Real:")
    period_mean, period_std = np.nanmean(real_periods), np.nanstd(real_periods)
    print(f"mean={period_mean:.6f}, std={period_std:.6f}")
    for label, trajectory in zip(ACTIVE_SIMULATORS, sim_trajectories):
        period = calculate_period_z(trajectory)
        sim_scores[label]["period_s"] = period
        print(label, ":", f"{period:.6f}")

    real_rows = [
        {"trial": path.stem, "frames": target_length, "period_s": period}
        for path, period in zip(real_files, real_periods)
    ]
    outputs.save_tables(
        OUTPUT_DIR,
        real_rows,
        list(sim_scores.values()),
        {"period_s": period_mean},
        {"period_s": period_std},
    )

    if outputs.SAVE_TRAJECTORY_PLOT:
        # Plot trajectories.
        plt.figure(figsize=(6, 6))
        plt.plot(real_mean["x"], real_mean["z"], label="Real")
        for label, trajectory in zip(ACTIVE_SIMULATORS, sim_trajectories):
            plt.plot(trajectory["x"], trajectory["z"], color=SIMULATOR_COLORS[label], label=label)
        plt.xlabel("X(mm)")
        plt.ylabel("Z(mm)")
        plt.legend()
        plt.grid(True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        plt.savefig(OUTPUT_DIR / "trajectory_comparison.png", dpi=PLOT_DPI)
        plt.show()

    if outputs.SAVE_ERROR_PLOTS:
        zt_path = plot_real_vs_simulation_z_t(
            real_trajectories[0],
            sim_trajectories,
            ACTIVE_SIMULATORS,
            fps=DEFAULT_FPS,
            output_path=OUTPUT_DIR / "real_vs_simulation_z_t.png",
        )
        print("z-t comparison saved:", zt_path)


if __name__ == "__main__":
    main()
