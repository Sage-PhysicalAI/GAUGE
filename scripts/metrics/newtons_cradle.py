"""Evaluate stationary intervals and momentum transfer in Newton's cradle."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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

# Input paths
ROOT_DIR = outputs.PROJECT_ROOT
RESULTS_DIR = ROOT_DIR / "results"
REAL_DIR = ROOT_DIR / "data" / "rigid" / "newton's cradle" / "json"
REAL_FILE_PATTERN = "*.json"
SIMULATOR_DIRS = {
    "Newton": RESULTS_DIR / "newton" / "newton's cradle" / MATERIAL / TASK,
    "IsaacSim": RESULTS_DIR / "isaacsim" / "newton's cradle" / MATERIAL / TASK,
    "Genesis": RESULTS_DIR / "genesis" / "newton's cradle" / MATERIAL / TASK,
}

# Output paths
OUTPUT_DIR = outputs.output_directory("newton's cradle", TRIAL, MATERIAL, TASK)

# Evaluation settings
CUTOFF_FRAMES = 1027  # Use None for the shortest measured trajectory length.
DEFAULT_FPS = 30.0
STATIC_VELOCITY_THRESHOLD_MM_S = 5.0
STATIC_POSITION_TOLERANCE_MM = 0.5
STATIC_MAX_GAP_S = 0.10
MIN_STATIC_DURATION_S = 0.2
MOTION_START_THRESHOLD_MM = 0.5
FIRST_PEAK_SEARCH_WINDOW_S = 2.0
BASELINE_WINDOW_S = 0.5
TAIL_BASELINE_WINDOW_S = 1.0
SIM_ACTIVE_RELEASE_HEIGHT_MM = 0.178669 * 1000.0
ACTIVE_BALL_MASS = 1.0
PASSIVE_BALL_MASS = 1.0

# Plot settings
SIMULATOR_COLORS = {"Newton": "#2196F3", "IsaacSim": "#4CAF50", "Genesis": "#FF9800"}
SHOW_PLOTS = True
PLOT_DPI = 300


# File selection
def get_simulation_file(simulator: str) -> Path:
    """Return the JSON path for the configured trial."""
    return SIMULATOR_DIRS[simulator] / f"{outputs.trial_id(TRIAL)}.json"


# Results for one trial
@dataclass
class MetricResult:
    source_type: str
    simulator: str
    filename: str
    fps: float
    sample_count: int

    passive_key: str
    active_key_or_reference: str

    passive_baseline_z_mm: float
    passive_first_bounce_peak_frame: int
    passive_first_bounce_peak_time_s: float
    passive_first_bounce_peak_z_mm: float
    passive_first_bounce_height_mm: float

    active_release_z_mm: float | None
    active_equilibrium_z_mm: float | None
    active_release_height_mm: float

    momentum_transfer_efficiency: float
    momentum_transfer_efficiency_percent: float

    longest_static_start_frame: int
    longest_static_end_frame: int
    longest_static_frame_count: int
    longest_static_duration_s: float


# Data loading
def find_real_json_files() -> list[Path]:
    return sorted(REAL_DIR.rglob(REAL_FILE_PATTERN))


def load_json(file_path: Path) -> dict[str, Any]:
    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except UnicodeDecodeError:
        with file_path.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {file_path}\n{exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Top-level JSON value must be an object: {file_path}")
    return data


def get_fps(data: dict[str, Any]) -> float:
    for key in ("fps", "FPS", "frame_rate", "frameRate"):
        if key in data:
            fps = float(data[key])
            if fps <= 0:
                raise ValueError(f"FPS must be greater than 0; got: {fps}")
            return fps
    return DEFAULT_FPS


def normalize_key(key: str) -> str:
    return key.lower().replace("-", "").replace("_", "").replace(" ", "")


def find_object_key(data: dict[str, Any], candidate_keys: tuple[str, ...]) -> str:
    for key in candidate_keys:
        if key in data and isinstance(data[key], dict):
            return key

    normalized_candidates = {normalize_key(key) for key in candidate_keys}
    for key, value in data.items():
        if isinstance(value, dict) and normalize_key(key) in normalized_candidates:
            return key

    raise KeyError(f"Object field not found; candidate names: {candidate_keys}")


def get_z_values(data: dict[str, Any], object_key: str) -> np.ndarray:
    object_data = data[object_key]
    if "z" not in object_data:
        raise KeyError(f"{object_key} is missing the z field")

    z = np.asarray(object_data["z"], dtype=float)
    if z.ndim != 1 or len(z) < 3:
        raise ValueError(f"{object_key}.z must be one-dimensional and contain at least 3 samples")
    if not np.all(np.isfinite(z)):
        raise ValueError(f"{object_key}.z contains NaN or infinite values")
    return z


# Baseline estimation and motion event detection
def initial_baseline(z: np.ndarray, fps: float) -> float:
    count = min(len(z), max(3, int(round(BASELINE_WINDOW_S * fps))))
    return float(np.median(z[:count]))


def tail_baseline(z: np.ndarray, fps: float) -> float:
    count = min(len(z), max(3, int(round(TAIL_BASELINE_WINDOW_S * fps))))
    return float(np.median(z[-count:]))


def find_motion_start(z: np.ndarray, baseline: float, threshold_mm: float) -> int:
    indices = np.flatnonzero(np.abs(z - baseline) > threshold_mm)
    return int(indices[0]) if len(indices) else 0


def find_first_bounce_peak(
    z: np.ndarray,
    fps: float,
    baseline: float,
    motion_threshold_mm: float = MOTION_START_THRESHOLD_MM,
    search_window_s: float = FIRST_PEAK_SEARCH_WINDOW_S,
) -> tuple[int, float, float]:
    motion_start = find_motion_start(z, baseline, motion_threshold_mm)
    search_end = min(len(z), motion_start + max(3, int(round(search_window_s * fps))))
    segment = z[motion_start:search_end]
    if len(segment) < 3:
        peak_index = int(np.argmax(z))
    else:
        local_peaks = [
            i
            for i in range(1, len(segment) - 1)
            if segment[i] > segment[i - 1] and segment[i] >= segment[i + 1]
        ]
        relative_index = (
            max(local_peaks, key=lambda i: segment[i]) if local_peaks else int(np.argmax(segment))
        )
        peak_index = motion_start + relative_index

    peak_z = float(z[peak_index])
    bounce_height = peak_z - baseline
    if bounce_height <= 0:
        raise ValueError(
            f"First rebound height must be positive: peak={peak_z:.6f} mm, baseline={baseline:.6f} mm"
        )
    return peak_index, peak_z, float(bounce_height)


def _fill_short_false_gaps(mask: np.ndarray, max_gap_frames: int) -> np.ndarray:
    result = mask.astype(bool, copy=True)
    if max_gap_frames <= 0 or len(result) == 0:
        return result

    index = 0
    while index < len(result):
        if result[index]:
            index += 1
            continue
        gap_start = index
        while index < len(result) and not result[index]:
            index += 1
        gap_end = index - 1
        gap_length = gap_end - gap_start + 1
        bounded_by_static = (
            gap_start > 0 and index < len(result) and result[gap_start - 1] and result[index]
        )
        if bounded_by_static and gap_length <= max_gap_frames:
            result[gap_start:index] = True
    return result


def _longest_range_limited_segment(
    values: np.ndarray, start: int, end: int, tolerance: float
) -> tuple[int, int]:
    from collections import deque

    min_q: deque[int] = deque()
    max_q: deque[int] = deque()
    left = start
    best_start, best_end = -1, -1

    for right in range(start, end + 1):
        while min_q and values[min_q[-1]] >= values[right]:
            min_q.pop()
        min_q.append(right)
        while max_q and values[max_q[-1]] <= values[right]:
            max_q.pop()
        max_q.append(right)

        while min_q and max_q and values[max_q[0]] - values[min_q[0]] > tolerance:
            if min_q[0] == left:
                min_q.popleft()
            if max_q[0] == left:
                max_q.popleft()
            left += 1

        if best_start < 0 or right - left > best_end - best_start:
            best_start, best_end = left, right

    return best_start, best_end


def calculate_longest_static_platform(
    z: np.ndarray,
    fps: float,
    search_start_frame: int = 0,
    velocity_threshold_mm_s: float = STATIC_VELOCITY_THRESHOLD_MM_S,
    position_tolerance_mm: float = STATIC_POSITION_TOLERANCE_MM,
    max_gap_s: float = STATIC_MAX_GAP_S,
    min_duration_s: float = MIN_STATIC_DURATION_S,
) -> tuple[int, int, int, float]:
    if fps <= 0:
        raise ValueError("FPS must be greater than 0")
    if not 0 <= search_start_frame < len(z):
        return -1, -1, 0, 0.0
    if velocity_threshold_mm_s < 0 or position_tolerance_mm < 0:
        raise ValueError("Rest-speed threshold and position tolerance must be non-negative")

    velocity = np.gradient(z, 1.0 / fps)
    static_mask = np.abs(velocity) <= velocity_threshold_mm_s
    static_mask[:search_start_frame] = False
    static_mask = _fill_short_false_gaps(
        static_mask, max_gap_frames=max(0, int(round(max_gap_s * fps)))
    )
    static_mask[:search_start_frame] = False
    minimum_frame_count = max(1, int(math.ceil(min_duration_s * fps)))
    best_start = best_end = -1
    index = search_start_frame
    while index < len(static_mask):
        if not static_mask[index]:
            index += 1
            continue

        run_start = index
        while index + 1 < len(static_mask) and static_mask[index + 1]:
            index += 1
        run_end = index

        candidate_start, candidate_end = _longest_range_limited_segment(
            z, run_start, run_end, position_tolerance_mm
        )
        candidate_count = candidate_end - candidate_start + 1 if candidate_start >= 0 else 0
        best_count = best_end - best_start + 1 if best_start >= 0 else 0
        if candidate_count >= minimum_frame_count and candidate_count > best_count:
            best_start, best_end = candidate_start, candidate_end

        index += 1

    if best_start < 0:
        return -1, -1, 0, 0.0

    frame_count = best_end - best_start + 1
    duration_s = frame_count / fps
    return best_start, best_end, frame_count, float(duration_s)


def calculate_first_bounce_momentum_efficiency(
    passive_bounce_height_mm: float,
    active_release_height_mm: float,
    active_mass: float = ACTIVE_BALL_MASS,
    passive_mass: float = PASSIVE_BALL_MASS,
) -> float:
    if passive_bounce_height_mm <= 0 or active_release_height_mm <= 0:
        raise ValueError(
            "Active release height and passive first-rebound height must both be positive"
        )
    if active_mass <= 0 or passive_mass <= 0:
        raise ValueError("Ball mass must be greater than 0")

    return (passive_mass / active_mass) * math.sqrt(
        passive_bounce_height_mm / active_release_height_mm
    )


# Evaluation for one trajectory
def process_real_json(file_path: Path, target_length: int | None = None) -> MetricResult:
    data = load_json(file_path)
    fps = get_fps(data)
    passive_key = find_object_key(data, ("ball-passive", "ball_passive", "ball passive"))
    active_key = find_object_key(data, ("ball-active", "ball_active", "ball active"))
    passive_z = get_z_values(data, passive_key)
    active_z = get_z_values(data, active_key)

    if target_length is not None:
        if target_length < 3:
            raise ValueError("The common truncation length must be at least 3 frames")
        available_frames = min(len(passive_z), len(active_z))
        if available_frames < target_length:
            raise ValueError(
                f"Only {available_frames} frames are available across the real trajectories; "
                f"fewer than the requested truncation length of {target_length} frames"
            )
        passive_z = passive_z[:target_length]
        active_z = active_z[:target_length]

    passive_base = float(passive_z[0])
    peak_frame, peak_z, bounce_height = find_first_bounce_peak(passive_z, fps, passive_base)
    active_release_z = float(active_z[0])
    active_equilibrium_z = passive_base
    active_release_height = abs(active_release_z - passive_base)
    if active_release_height <= 0:
        raise ValueError(
            "The active ball starts at the passive-ball baseline, so the release height cannot be determined."
        )

    efficiency = calculate_first_bounce_momentum_efficiency(
        passive_bounce_height_mm=bounce_height, active_release_height_mm=active_release_height
    )
    static_start, static_end, static_count, static_duration = calculate_longest_static_platform(
        passive_z, fps, search_start_frame=min(peak_frame + 1, len(passive_z) - 1)
    )

    return MetricResult(
        source_type="real",
        simulator="experiment",
        filename=str(file_path),
        fps=fps,
        sample_count=len(passive_z),
        passive_key=passive_key,
        active_key_or_reference=f"{active_key}.z[0] relative to {passive_key}.z[0]",
        passive_baseline_z_mm=passive_base,
        passive_first_bounce_peak_frame=peak_frame,
        passive_first_bounce_peak_time_s=peak_frame / fps,
        passive_first_bounce_peak_z_mm=peak_z,
        passive_first_bounce_height_mm=bounce_height,
        active_release_z_mm=active_release_z,
        active_equilibrium_z_mm=active_equilibrium_z,
        active_release_height_mm=active_release_height,
        momentum_transfer_efficiency=efficiency,
        momentum_transfer_efficiency_percent=efficiency * 100.0,
        longest_static_start_frame=static_start,
        longest_static_end_frame=static_end,
        longest_static_frame_count=static_count,
        longest_static_duration_s=static_duration,
    )


def process_simulation_json(
    simulator: str, file_path: Path, target_length: int | None = None
) -> MetricResult:
    data = load_json(file_path)
    fps = get_fps(data)
    passive_key = find_object_key(data, ("ball-5", "ball_5", "ball5"))
    passive_z = get_z_values(data, passive_key)

    if target_length is not None:
        if target_length < 3:
            raise ValueError("The common truncation length must be at least 3 frames")
        if len(passive_z) < target_length:
            raise ValueError(
                f"Simulation trajectory has only {len(passive_z)} frames, fewer than the common truncation length of {target_length} frames"
            )
        passive_z = passive_z[:target_length]

    passive_base = initial_baseline(passive_z, fps)
    peak_frame, peak_z, bounce_height = find_first_bounce_peak(passive_z, fps, passive_base)
    efficiency = calculate_first_bounce_momentum_efficiency(
        passive_bounce_height_mm=bounce_height,
        active_release_height_mm=SIM_ACTIVE_RELEASE_HEIGHT_MM,
    )
    static_start, static_end, static_count, static_duration = calculate_longest_static_platform(
        passive_z, fps, search_start_frame=min(peak_frame + 1, len(passive_z) - 1)
    )

    return MetricResult(
        source_type="simulation",
        simulator=simulator,
        filename=str(file_path),
        fps=fps,
        sample_count=len(passive_z),
        passive_key=passive_key,
        active_key_or_reference="fixed_release_height_178.669_mm",
        passive_baseline_z_mm=passive_base,
        passive_first_bounce_peak_frame=peak_frame,
        passive_first_bounce_peak_time_s=peak_frame / fps,
        passive_first_bounce_peak_z_mm=peak_z,
        passive_first_bounce_height_mm=bounce_height,
        active_release_z_mm=None,
        active_equilibrium_z_mm=None,
        active_release_height_mm=SIM_ACTIVE_RELEASE_HEIGHT_MM,
        momentum_transfer_efficiency=efficiency,
        momentum_transfer_efficiency_percent=efficiency * 100.0,
        longest_static_start_frame=static_start,
        longest_static_end_frame=static_end,
        longest_static_frame_count=static_count,
        longest_static_duration_s=static_duration,
    )


def calculate_real_statistics(results: list[MetricResult]) -> list[dict[str, float | int | str]]:
    real_results = [r for r in results if r.source_type == "real"]
    if not real_results:
        raise ValueError("No real experiment results were loaded successfully.")

    metric_arrays = {
        "first_bounce_momentum_transfer_efficiency_percent": np.asarray(
            [r.momentum_transfer_efficiency_percent for r in real_results], dtype=float
        ),
        "longest_static_platform_duration_s": np.asarray(
            [r.longest_static_duration_s for r in real_results], dtype=float
        ),
    }

    rows: list[dict[str, float | int | str]] = []
    n = len(real_results)
    for metric_name, values in metric_arrays.items():
        rows.append(
            {
                "metric": metric_name,
                "mean": float(np.mean(values)),
                "sample_standard_deviation": (
                    float(np.std(values, ddof=1)) if n >= 2 else float("nan")
                ),
                "sample_count": n,
            }
        )
    return rows


def save_cradle_tables(results, statistics_rows):
    labels = {label.lower(): label for label in ACTIVE_SIMULATORS}
    real_rows, sim_rows = [], []
    for result in results:
        scores = {
            "frames": result.sample_count,
            "first_bounce_momentum_transfer_efficiency_percent": result.momentum_transfer_efficiency_percent,
            "longest_static_platform_duration_s": result.longest_static_duration_s,
        }
        if result.source_type == "real":
            real_rows.append({"trial": Path(result.filename).stem, **scores})
        else:
            sim_rows.append({"simulator": labels[result.simulator], **scores})

    mean = {row["metric"]: row["mean"] for row in statistics_rows}
    std = {row["metric"]: row["sample_standard_deviation"] for row in statistics_rows}
    outputs.save_tables(OUTPUT_DIR, real_rows, sim_rows, mean, std)
    if outputs.SAVE_INTERMEDIATE_DATA:
        outputs.save_csv(OUTPUT_DIR / "metrics_detail.csv", [asdict(r) for r in results])


def print_final_results(
    results: list[MetricResult],
    statistics_rows: list[dict[str, float | int | str]] | None,
    target_length: int | None = None,
) -> None:
    print("\nFinal results")
    print("-" * 72)
    if target_length is not None:
        print(f"Common analysis length: {target_length} frames")

    if statistics_rows:
        labels = {
            "first_bounce_momentum_transfer_efficiency_percent": (
                "Real trajectory first-rebound momentum-transfer efficiency",
                "%",
            ),
            "longest_static_platform_duration_s": (
                "Longest stationary interval in real trajectory",
                "s",
            ),
        }
        for row in statistics_rows:
            metric = str(row["metric"])
            label, unit = labels.get(metric, (metric, ""))
            mean = float(row["mean"])
            std = float(row["sample_standard_deviation"])
            count = int(row["sample_count"])
            suffix = f" {unit}" if unit else ""
            if math.isnan(std):
                print(
                    f"{label}: {mean:.4f}{suffix} "
                    f"(n={count}; sample standard deviation unavailable)"
                )
            else:
                print(f"{label}: {mean:.4f} ± {std:.4f}{suffix} (n={count} )")

    simulation_results = [result for result in results if result.source_type == "simulation"]
    if simulation_results:
        print("\nSimulation results")
        for result in simulation_results:
            print(
                f"{result.simulator}: "
                f"Momentum-transfer efficiency "
                f"{result.momentum_transfer_efficiency_percent:.4f}% ; "
                f"Longest stationary interval "
                f"{result.longest_static_duration_s:.4f} s"
            )

    print("-" * 72)


# Trajectory plots
def _safe_plot_filename(result: MetricResult) -> str:
    source_name = Path(result.filename).stem
    prefix = result.simulator if result.source_type == "simulation" else "real"
    return f"{prefix}_{source_name}_static_platform.png"


def load_passive_z_for_result(result: MetricResult, target_length: int | None) -> np.ndarray:
    data = load_json(Path(result.filename))
    z = get_z_values(data, result.passive_key)
    if target_length is not None:
        z = z[:target_length]
    return z


def plot_static_platform_result(
    result: MetricResult,
    target_length: int | None,
    output_dir: Path,
    save_plot: bool = True,
    show_plot: bool = SHOW_PLOTS,
) -> Path | None:
    z = load_passive_z_for_result(result, target_length)
    time_s = np.arange(len(z), dtype=float) / result.fps
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(time_s, z, linewidth=1.2, label="Passive-ball z")

    start = result.longest_static_start_frame
    end = result.longest_static_end_frame
    if start >= 0 and end >= start and end < len(z):
        start_time = start / result.fps
        end_time = (end + 1) / result.fps
        ax.axvspan(
            start_time,
            end_time,
            alpha=0.25,
            label=(f"Longest static platform ({result.longest_static_duration_s:.3f} s)"),
        )
        ax.axvline(start_time, linestyle="--", linewidth=1.0)
        ax.axvline(end_time, linestyle="--", linewidth=1.0)

        middle = (start + end) // 2
        ax.annotate(
            f"{result.longest_static_duration_s:.3f} s\nframes {start}–{end}",
            xy=(time_s[middle], z[middle]),
            xytext=(0, 20),
            textcoords="offset points",
            ha="center",
            arrowprops={"arrowstyle": "->"},
        )
    else:
        ax.text(0.5, 0.92, "No valid static platform detected", transform=ax.transAxes, ha="center")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("z (mm)")
    ax.set_title(f"{result.source_type}: {result.simulator} | {Path(result.filename).name}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    saved_path: Path | None = None
    if save_plot:
        output_dir.mkdir(parents=True, exist_ok=True)
        saved_path = output_dir / _safe_plot_filename(result)
        fig.savefig(saved_path, dpi=PLOT_DPI, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def plot_all_results(
    results: list[MetricResult], target_length: int | None, output_dir: Path
) -> list[Path]:
    saved_paths: list[Path] = []
    for result in results:
        path = plot_static_platform_result(
            result, target_length, output_dir, save_plot=True, show_plot=SHOW_PLOTS
        )
        if path is not None:
            saved_paths.append(path)
    return saved_paths


# Height over time
def plot_real_vs_simulation_z_t(
    results: list[MetricResult],
    target_length: int | None,
    output_path: Path,
    save_plot: bool = True,
    show_plot: bool = SHOW_PLOTS,
) -> Path | None:
    real_results = [result for result in results if result.source_type == "real"]
    simulation_results = {
        result.simulator: result for result in results if result.source_type == "simulation"
    }

    if not real_results:
        print("Warning: no real trajectories are available for the z-t comparison plot.")
        return None

    real_result = real_results[0]
    real_z = load_passive_z_for_result(real_result, target_length)
    real_time = np.arange(len(real_z), dtype=float) / real_result.fps
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(real_time, real_z, linewidth=1.8, color="r", label="Real sample")

    plotted_simulation_count = 0
    for label in ACTIVE_SIMULATORS:
        result = simulation_results.get(label.lower())
        if result is None:
            continue

        sim_z = load_passive_z_for_result(result, target_length)
        sim_time = np.arange(len(sim_z), dtype=float) / result.fps
        ax.plot(sim_time, sim_z, linewidth=1.5, color=SIMULATOR_COLORS[label], label=label)
        plotted_simulation_count += 1

    if plotted_simulation_count == 0:
        plt.close(fig)
        print("Warning: no simulation trajectories are available for the z-t comparison plot.")
        return None
    ax.tick_params(axis="both", width=1.5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_xlabel("t (s)", fontsize=15)
    ax.set_ylabel("Z (mm)", fontsize=15)
    ax.set_title("Newton's cradle\n(Z-t)", fontsize=15)
    ax.legend(loc="best", prop={"size": 12})
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    saved_path: Path | None = None
    if save_plot:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=PLOT_DPI, bbox_inches="tight")
        saved_path = output_path

    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


def get_real_trajectory_length(file_path: Path) -> int:
    data = load_json(file_path)
    passive_key = find_object_key(data, ("ball-passive", "ball_passive", "ball passive"))
    active_key = find_object_key(data, ("ball-active", "ball_active", "ball active"))
    passive_z = get_z_values(data, passive_key)
    active_z = get_z_values(data, active_key)
    return min(len(passive_z), len(active_z))


# Evaluation entry point
def main() -> None:
    results: list[MetricResult] = []
    errors: list[str] = []
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    real_files: list[Path] = []
    target_length: int | None = None

    if not REAL_DIR.exists():
        errors.append(f"Real-data directory does not exist: {REAL_DIR}")
    else:
        real_files = find_real_json_files()
        if not real_files:
            errors.append(f"No JSON files found in directory: {REAL_DIR}")
        else:
            valid_lengths: list[int] = []
            for file_path in real_files:
                try:
                    valid_lengths.append(get_real_trajectory_length(file_path))
                except Exception as exc:
                    message = f"[Failed] Unable to read real trajectory length: {file_path}\n       Cause: {exc}"
                    errors.append(message)
                    print(message)

            if valid_lengths:
                shortest_real_length = min(valid_lengths)
                if CUTOFF_FRAMES is None:
                    target_length = shortest_real_length
                else:
                    if not isinstance(CUTOFF_FRAMES, int):
                        raise TypeError("CUTOFF_FRAMES must be an integer or None")
                    if CUTOFF_FRAMES < 3:
                        raise ValueError("CUTOFF_FRAMES must be at least 3")
                    if CUTOFF_FRAMES > shortest_real_length:
                        raise ValueError(
                            f"Requested truncation length {CUTOFF_FRAMES} frames exceeds the shortest real trajectory length of "
                            f"{shortest_real_length} frames"
                        )
                    target_length = CUTOFF_FRAMES

        for file_path in real_files:
            try:
                results.append(process_real_json(file_path, target_length))
            except Exception as exc:
                message = f"[Failed] Real data: {file_path}\n       Cause: {exc}"
                errors.append(message)
                print(message)

    # Evaluate each active simulator.
    for label in ACTIVE_SIMULATORS:
        sim_file = get_simulation_file(label)
        simulator = label.lower()
        if not sim_file.exists():
            message = f"[Failed] {simulator} File does not exist: {sim_file}"
            errors.append(message)
            print(message)
            continue
        try:
            results.append(process_simulation_json(simulator, sim_file, target_length))
        except Exception as exc:
            message = f"[Failed] Simulation data: {simulator}\n       File: {sim_file}\n       Cause: {exc}"
            errors.append(message)
            print(message)

    if not results:
        print("\nNo data was successfully processed.")
        return

    statistics_rows = []
    if any(r.source_type == "real" for r in results):
        statistics_rows = calculate_real_statistics(results)

    print_final_results(results, statistics_rows, target_length)
    save_cradle_tables(results, statistics_rows)
    if outputs.SAVE_ERROR_PLOTS:
        plot_dir = OUTPUT_DIR / "static_platform_plots"
        if plot_all_results(results, target_length, plot_dir):
            print(f"Trajectory plots saved to: {plot_dir}")

    if outputs.SAVE_TRAJECTORY_PLOT:
        comparison_plot_path = plot_real_vs_simulation_z_t(
            results,
            target_length,
            OUTPUT_DIR / "trajectory_comparison.png",
            save_plot=True,
            show_plot=SHOW_PLOTS,
        )
        if comparison_plot_path is not None:
            print(
                f"Ground-truth and simulation z-t comparison plot saved to: {comparison_plot_path}"
            )

    if errors:
        print("\nThe following files failed to process:")
        for error in errors:
            print(error)


if __name__ == "__main__":
    main()
