"""Evaluate Gaussian curvature during textile stretching."""

import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize, TwoSlopeNorm
from scipy.interpolate import griddata
from scipy.optimize import linear_sum_assignment

try:
    from metrics import _outputs as outputs
except ModuleNotFoundError:  # Direct execution from the metrics directory.
    import _outputs as outputs

# Experiment settings
MATERIAL = "satin"
TASK = "default"
TRIAL = "1"
ACTIVE_SIMULATORS = ("Newton", "IsaacSim", "Genesis")

# Input paths
ROOT_DIR = outputs.PROJECT_ROOT
RESULTS_DIR = ROOT_DIR / "results"
REAL_DIR = ROOT_DIR / "data" / "textile" / "textile stretching" / "json" / MATERIAL
REAL_FILE_PATTERN = "*.json"
SIMULATOR_DIRS = {
    "Newton": RESULTS_DIR / "newton" / "textile stretching" / MATERIAL / TASK,
    "IsaacSim": RESULTS_DIR / "isaacsim" / "textile stretching" / MATERIAL / TASK,
    "Genesis": RESULTS_DIR / "genesis" / "textile stretching" / MATERIAL / TASK,
}
CONFIG_FILE = ROOT_DIR / "metadata" / "textile" / "textile stretching.json"

# Output paths
OUTPUT_DIR = outputs.output_directory("textile stretching", TRIAL, MATERIAL, TASK)

# Markers and geometry
EXPECTED_MARKER_COUNT = 25
REAL_MARKER_START = 1
REAL_MARKER_END = EXPECTED_MARKER_COUNT
SIM_MARKER_START = 0
SIM_MARKER_END = EXPECTED_MARKER_COUNT - 1
EPS = 1e-12

# Evaluation settings
DEFAULT_FPS = 30.0
REAL_ANIMATION_REFERENCE_INDEX = 0
REAL_TRAJECTORY_ALIGN_MODE = "truncate"  # truncate / resample / dtw
REAL_TRAJECTORY_RESAMPLE_FRAMES = None
REAL_BASELINE_LEAVE_ONE_OUT = True
RMSE_STD_DDOF = 1

# Dynamic time warping (DTW)
COMPUTE_DTW_METRICS = False
DTW_LOCAL_COST = "euclidean"  # euclidean / sum_absolute / squared / absolute
DTW_BAND_RATIO = None
DTW_PER_MARKER_INDEPENDENT = False
DTW_FRAME_WARNING = 3000
REPORT_C1_CONVENTION = False  # C-1 uses per-frame vector norms.

# Plot settings
SIMULATOR_COLORS = {"Newton": "#2196F3", "IsaacSim": "#4CAF50", "Genesis": "#FF9800"}
PLOT_DPI = 300
PLOT_RESULTS = outputs.SAVE_ERROR_PLOTS
PLOT_REAL_BASELINE = False
SHOW_PLOTS = True

GENERATE_3D_ANIMATION = outputs.SAVE_ANIMATION
ANIMATION_FPS = 15
ANIMATION_MAX_FRAMES = 300
ANIMATION_DPI = 110
ANIMATION_POINT_SIZE = 42
ANIMATION_TEXT_SIZE = 8
ANIMATION_DRAW_FACES = True
ANIMATION_MARGIN_RATIO = 0.10
ANIMATION_ELEVATION = 25
ANIMATION_AZIMUTH = -60
ANIMATION_SHOW_FRAME_NUMBER = True

GENERATE_CURVATURE_HEATMAP_ANIMATION = False
CURVATURE_GRID_ROWS = 7
CURVATURE_GRID_COLS = 7
CURVATURE_HEATMAP_FPS = 15
CURVATURE_HEATMAP_MAX_FRAMES = 300
CURVATURE_HEATMAP_DPI = 120
CURVATURE_COLOR_PERCENTILE = 98.0
CURVATURE_CENTER_ZERO = True
CURVATURE_SHOW_PIXEL_VALUES = True
CURVATURE_SHOW_MARKER_INDEX = True
CURVATURE_VALUE_FORMAT = ".3f"
CURVATURE_INTERPOLATION_METHOD = "linear"


# File selection
def get_simulation_file(simulator: str) -> Path:
    """Return the JSON path for the configured trial."""
    return SIMULATOR_DIRS[simulator] / f"{outputs.trial_id(TRIAL)}.json"


# Data loading
def load_json(file_path: Path) -> dict:
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File does not exist: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# Marker parsing
def find_marker_container(data):
    if not isinstance(data, dict):
        raise TypeError("Top-level JSON value must be a dictionary.")

    possible_container_names = ["textile", "markers", "marker", "cloth", "fabric"]

    for container_name in possible_container_names:
        if container_name in data and isinstance(data[container_name], dict):
            container = data[container_name]

            if any(str(key).startswith("marker") for key in container.keys()):
                return container

    if any(str(key).startswith("marker") for key in data.keys()):
        return data

    raise KeyError(f"Marker data not found.\nTop-level JSON keys: {list(data.keys())}")


def get_xyz(marker_data, marker_name):
    if not isinstance(marker_data, dict):
        raise TypeError(f"{marker_name} data must be a dictionary.")

    for coordinate_name in ["x", "y", "z"]:
        if coordinate_name not in marker_data:
            raise KeyError(
                f"{marker_name} is missing fields "
                f"'{coordinate_name}'.\n"
                f"Available fields: {list(marker_data.keys())}"
            )

    x = np.asarray(marker_data["x"], dtype=float).reshape(-1)
    y = np.asarray(marker_data["y"], dtype=float).reshape(-1)
    z = np.asarray(marker_data["z"], dtype=float).reshape(-1)

    if not (len(x) == len(y) == len(z)):
        raise ValueError(
            f"{marker_name} has mismatched x, y, and z lengths: x={len(x)}, y={len(y)}, z={len(z)}"
        )

    if len(x) == 0:
        raise ValueError(f"{marker_name} contains no samples.")

    return np.column_stack((x, y, z))


def load_real_markers(data):
    container = find_marker_container(data)
    marker_arrays = []
    marker_names = []

    for marker_number in range(REAL_MARKER_START, REAL_MARKER_END + 1):
        marker_name = f"marker-{marker_number:02d}"

        if marker_name not in container:
            available_markers = sorted(
                [str(key) for key in container.keys() if str(key).startswith("marker")]
            )

            raise KeyError(
                f"Real data file does not contain marker: {marker_name}\n"
                f"Available markers: {available_markers}"
            )

        xyz = get_xyz(container[marker_name], marker_name)

        marker_arrays.append(xyz)
        marker_names.append(marker_name)

    frame_counts = [marker.shape[0] for marker in marker_arrays]

    if len(set(frame_counts)) != 1:
        details = {marker_names[index]: frame_counts[index] for index in range(len(marker_names))}

        raise ValueError(f"Real markers have inconsistent frame counts:\n{details}")

    positions = np.stack(marker_arrays, axis=0)

    # Move the frame axis first to obtain shape (frames, markers, 3).
    positions = np.transpose(positions, (1, 0, 2))

    print("\nReal data")
    print("-" * 70)
    print(f"Marker count: {positions.shape[1]}")
    print(f"Frame count: {positions.shape[0]}")
    print(f"Marker range: {marker_names[0]} to {marker_names[-1]}")

    return positions, marker_names


def extract_marker_number(name):
    match = re.search(r"(\d+)$", str(name))

    if match is None:
        raise ValueError(f"Could not extract an index from marker name: {name}")

    return int(match.group(1))


def load_sim_markers(data):
    container = find_marker_container(data)
    expected_names = [
        f"marker_{index:02d}" for index in range(SIM_MARKER_START, SIM_MARKER_END + 1)
    ]

    if all(name in container for name in expected_names):
        marker_names = expected_names
    else:
        marker_names = [str(key) for key in container.keys() if str(key).startswith("marker")]

        marker_names = sorted(marker_names, key=extract_marker_number)

    if len(marker_names) != EXPECTED_MARKER_COUNT:
        raise ValueError(
            "Incorrect number of simulation markers.\n"
            f"Expected: {EXPECTED_MARKER_COUNT}\n"
            f"Actual: {len(marker_names)}\n"
            f"Name: {marker_names}"
        )

    marker_arrays = []

    for marker_name in marker_names:
        xyz = get_xyz(container[marker_name], marker_name)

        marker_arrays.append(xyz)

    frame_counts = [marker.shape[0] for marker in marker_arrays]

    if len(set(frame_counts)) != 1:
        details = {marker_names[index]: frame_counts[index] for index in range(len(marker_names))}

        raise ValueError(f"Simulation markers have inconsistent frame counts:\n{details}")

    positions = np.stack(marker_arrays, axis=0)
    positions = np.transpose(positions, (1, 0, 2))

    print("\nSimulation data")
    print("-" * 70)
    print(f"Marker count: {positions.shape[1]}")
    print(f"Frame count: {positions.shape[0]}")
    print(f"Marker range: {marker_names[0]} to {marker_names[-1]}")

    return positions, marker_names


# Geometry configuration
def get_nested_value(data, path):
    current = data

    for key in path:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None

    return current


def find_config_markers(config):
    candidate_paths = [
        ("markers", "translation"),
        ("marker", "translation"),
        ("textile", "markers", "translation"),
        ("textile", "marker", "translation"),
        ("cloth", "markers", "translation"),
    ]

    for path in candidate_paths:
        value = get_nested_value(config, path)

        if value is None:
            continue

        array = np.asarray(value, dtype=float)

        if array.ndim == 2 and array.shape[1] == 3:
            return array

    raise KeyError("Marker translations were not found in the configuration.")


def find_config_faces(config):
    candidate_paths = [
        ("markers", "faces"),
        ("marker", "faces"),
        ("textile", "markers", "faces"),
        ("textile", "marker", "faces"),
        ("cloth", "markers", "faces"),
        ("faces",),
    ]

    for path in candidate_paths:
        value = get_nested_value(config, path)

        if value is None:
            continue

        faces = np.asarray(value, dtype=int)

        if faces.ndim == 2 and faces.shape[1] == 3:
            return faces

    raise KeyError("Triangle faces were not found in the configuration.")


def find_marker_group(config, group_name):
    candidate_paths = [
        ("markers", group_name),
        ("marker", group_name),
        ("textile", "markers", group_name),
        ("textile", "marker", group_name),
        ("cloth", "markers", group_name),
        (group_name,),
    ]

    for path in candidate_paths:
        value = get_nested_value(config, path)

        if value is not None:
            return np.asarray(value, dtype=int).reshape(-1)

    return np.array([], dtype=int)


def convert_group_indices_if_needed(corner, edge, inner, marker_count):
    non_empty_groups = [group for group in [corner, edge, inner] if len(group) > 0]

    if not non_empty_groups:
        return corner, edge, inner

    all_indices = np.concatenate(non_empty_groups)

    if np.max(all_indices) == marker_count:
        print("Detected 1-based corner/edge/inner indices; 1-based  indices converted to 0-based.")

        corner = corner - 1
        edge = edge - 1
        inner = inner - 1

    return corner, edge, inner


def load_config(config):
    translations = find_config_markers(config)
    faces = find_config_faces(config)
    corner = find_marker_group(config, "corner")
    edge = find_marker_group(config, "edge")
    inner = find_marker_group(config, "inner")
    marker_count = translations.shape[0]

    if marker_count != EXPECTED_MARKER_COUNT:
        raise ValueError(f"Incorrect number of markers in configuration: {marker_count}")

    if len(faces) == 0:
        raise ValueError("No faces are defined in the configuration.")

    if np.min(faces) < 0:
        raise ValueError("Face indices must be non-negative.")

    if np.max(faces) == marker_count:
        print("Detected 1-based face indices; converted to 0-based.")

        faces = faces - 1

    if np.max(faces) >= marker_count:
        raise ValueError("Face indices exceed the marker index range.")

    (corner, edge, inner) = convert_group_indices_if_needed(corner, edge, inner, marker_count)

    for group_name, indices in [("corner", corner), ("edge", edge), ("inner", inner)]:
        if len(indices) == 0:
            continue

        if np.min(indices) < 0 or np.max(indices) >= marker_count:
            raise ValueError(f"{group_name} contains invalid indices: {indices.tolist()}")

    print("\nConfiguration")
    print("-" * 70)
    print(f"Marker count: {marker_count}")
    print(f"Triangle count: {len(faces)}")
    print(f"corner: {corner.tolist()}")
    print(f"edge: {edge.tolist()}")
    print(f"inner: {inner.tolist()}")

    return {
        "translations": translations,
        "faces": faces,
        "corner": corner,
        "edge": edge,
        "inner": inner,
    }


# Scale estimation and marker matching
def estimate_best_config_scale(observed_first_frame, config_positions):
    candidate_scales = [1.0, 10.0, 100.0, 1000.0, 0.1, 0.01, 0.001]

    best_scale = None
    best_mean_distance = np.inf

    for scale in candidate_scales:
        scaled_config = config_positions * scale
        distance_matrix = np.linalg.norm(
            observed_first_frame[:, None, :] - scaled_config[None, :, :], axis=2
        )
        row_indices, column_indices = linear_sum_assignment(distance_matrix)

        mean_distance = float(np.mean(distance_matrix[row_indices, column_indices]))

        if mean_distance < best_mean_distance:
            best_mean_distance = mean_distance
            best_scale = scale

    print("\nChecking configuration coordinate units")
    print("-" * 70)
    print(f"Automatically selected scale factor: {best_scale}")
    print(f"Mean marker-binding distance: {best_mean_distance:.10f}")

    return best_scale


def bind_markers_to_config(positions, marker_names, config_positions, label):
    first_frame = positions[0]
    scale = estimate_best_config_scale(first_frame, config_positions)
    scaled_config = config_positions * scale
    distance_matrix = np.linalg.norm(first_frame[:, None, :] - scaled_config[None, :, :], axis=2)
    data_indices, config_indices = linear_sum_assignment(distance_matrix)
    mapping = {}

    for data_index, config_index in zip(data_indices, config_indices):
        mapping[int(config_index)] = int(data_index)

    config_marker_count = len(config_positions)

    if len(mapping) != config_marker_count:
        raise RuntimeError(
            f"{label} marker binding is incomplete: {len(mapping)}/{config_marker_count}"
        )

    reordered_positions = np.full((positions.shape[0], config_marker_count, 3), np.nan, dtype=float)

    binding_rows = []

    print(f"\n{label} marker binding results")
    print("-" * 70)

    for config_index in range(config_marker_count):
        data_index = mapping[config_index]

        reordered_positions[:, config_index, :] = positions[:, data_index, :]

        distance = float(distance_matrix[data_index, config_index])
        marker_name = marker_names[data_index]

        print(f"config index {config_index:02d} <-- {marker_name}, distance={distance:.10f}")

        binding_rows.append(
            {
                "config_index": int(config_index),
                "data_index": int(data_index),
                "marker_name": marker_name,
                "first_frame_distance": distance,
                "config_scale": float(scale),
            }
        )

    return (reordered_positions, mapping, binding_rows, scale)


# Gaussian curvature of the surface
def triangle_angle(vertex, point_a, point_b):
    vector_a = point_a - vertex
    vector_b = point_b - vertex
    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    if norm_a < EPS or norm_b < EPS:
        return np.nan

    cosine = np.dot(vector_a, vector_b) / (norm_a * norm_b)
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.arccos(cosine))


def create_vertex_type_array(marker_count, corner, edge, inner):
    vertex_type = np.zeros(marker_count, dtype=int)

    if len(inner) > 0:
        vertex_type[inner] = 0

    if len(edge) > 0:
        vertex_type[edge] = 1

    if len(corner) > 0:
        vertex_type[corner] = 2

    return vertex_type


def compute_gaussian_curvature_frame(points, faces, vertex_type):
    marker_count = points.shape[0]
    angle_sums = np.zeros(marker_count, dtype=float)
    valid_angle_counts = np.zeros(marker_count, dtype=int)

    for face in faces:
        i, j, k = map(int, face)
        point_i = points[i]
        point_j = points[j]
        point_k = points[k]

        if not (
            np.all(np.isfinite(point_i))
            and np.all(np.isfinite(point_j))
            and np.all(np.isfinite(point_k))
        ):
            continue

        angle_i = triangle_angle(point_i, point_j, point_k)
        angle_j = triangle_angle(point_j, point_k, point_i)
        angle_k = triangle_angle(point_k, point_i, point_j)

        if np.isfinite(angle_i):
            angle_sums[i] += angle_i
            valid_angle_counts[i] += 1

        if np.isfinite(angle_j):
            angle_sums[j] += angle_j
            valid_angle_counts[j] += 1

        if np.isfinite(angle_k):
            angle_sums[k] += angle_k
            valid_angle_counts[k] += 1

    curvature = np.full(marker_count, np.nan, dtype=float)

    for marker_index in range(marker_count):
        if valid_angle_counts[marker_index] == 0:
            continue

        marker_type = vertex_type[marker_index]

        if marker_type == 2:
            reference_angle = np.pi / 2.0
        elif marker_type == 1:
            reference_angle = np.pi
        else:
            reference_angle = 2.0 * np.pi

        curvature[marker_index] = reference_angle - angle_sums[marker_index]

    return curvature


def compute_all_curvatures(positions, faces, vertex_type):
    frame_count = positions.shape[0]
    marker_count = positions.shape[1]

    curvatures = np.full((frame_count, marker_count), np.nan, dtype=float)

    for frame_index in range(frame_count):
        curvatures[frame_index] = compute_gaussian_curvature_frame(
            positions[frame_index], faces, vertex_type
        )

    return curvatures


# Frame count alignment and error statistics
def align_frame_count(real_positions, sim_positions):
    real_frame_count = real_positions.shape[0]
    sim_frame_count = sim_positions.shape[0]
    common_frame_count = min(real_frame_count, sim_frame_count)

    if real_frame_count != sim_frame_count:
        print("\nWarning: real and simulation frame counts differ")
        print("-" * 70)
        print(f"real Frame count: {real_frame_count}")
        print(f"simulation Frame count: {sim_frame_count}")
        print(f"Using the first {common_frame_count} frames for comparison")

    return (real_positions[:common_frame_count], sim_positions[:common_frame_count])


def compute_error_metrics(real_curvature, sim_curvature, corner, edge, inner):
    difference = sim_curvature - real_curvature
    absolute_difference = np.abs(difference)
    squared_difference = difference**2
    frame_mae = np.nanmean(absolute_difference, axis=1)
    frame_rmse = np.sqrt(np.nanmean(squared_difference, axis=1))
    frame_signed_mean = np.nanmean(difference, axis=1)
    marker_mae = np.nanmean(absolute_difference, axis=0)
    marker_rmse = np.sqrt(np.nanmean(squared_difference, axis=0))

    results = {
        "difference": difference,
        "absolute_difference": absolute_difference,
        "frame_mae": frame_mae,
        "frame_rmse": frame_rmse,
        "frame_signed_mean": frame_signed_mean,
        "marker_mae": marker_mae,
        "marker_rmse": marker_rmse,
        "overall_mae": float(np.nanmean(absolute_difference)),
        "overall_rmse": float(np.sqrt(np.nanmean(squared_difference))),
        "overall_signed_mean": float(np.nanmean(difference)),
    }

    groups = {"corner": corner, "edge": edge, "inner": inner}
    group_metrics = {}

    for group_name, indices in groups.items():
        if len(indices) == 0:
            continue

        group_absolute_error = absolute_difference[:, indices]
        group_squared_error = squared_difference[:, indices]

        group_metrics[group_name] = {
            "mae": float(np.nanmean(group_absolute_error)),
            "rmse": float(np.sqrt(np.nanmean(group_squared_error))),
            "frame_mae": np.nanmean(group_absolute_error, axis=1),
        }

        group_metrics[group_name].update(compute_vector_norm_metrics(difference[:, indices]))

    results["group_metrics"] = group_metrics

    # Store per-frame vector norm statistics separately from elementwise RMSE.
    results.update(compute_vector_norm_metrics(difference))

    return results


def compute_vector_norm_metrics(difference, prefix=""):
    marker_count = difference.shape[1]
    frame_norm_squared = safe_nanmean(difference**2, axis=1) * marker_count
    frame_norm = np.sqrt(frame_norm_squared)

    return {
        f"{prefix}frame_vector_norm": frame_norm,
        f"{prefix}rmse_vector_norm": float(np.sqrt(safe_nanmean(frame_norm_squared))),
        f"{prefix}mean_vector_norm": float(safe_nanmean(frame_norm)),
    }


def safe_nanmean(values, axis=None):
    values = np.asarray(values, dtype=float)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        return np.nanmean(values, axis=axis)


def safe_nanstd(values, axis=None, ddof=None):
    if ddof is None:
        ddof = RMSE_STD_DDOF

    values = np.asarray(values, dtype=float)
    valid_count = np.sum(np.isfinite(values), axis=axis)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)

        result = np.nanstd(values, axis=axis, ddof=ddof)

    result = np.where(valid_count > ddof, result, np.nan)

    if axis is None:
        return float(result)

    return result


# Load and align measured trajectories
def natural_sort_key(file_path):
    parts = re.split(r"(\d+)", Path(file_path).stem)

    return [int(part) if part.isdigit() else part.lower() for part in parts]


def find_real_json_files() -> list[Path]:
    if not REAL_DIR.exists():
        raise FileNotFoundError(f"Real-data directory does not exist: {REAL_DIR}")

    files = [path for path in REAL_DIR.glob(REAL_FILE_PATTERN) if path.is_file()]
    files = sorted(files, key=natural_sort_key)

    if not files:
        raise FileNotFoundError(
            "No files matched in the real-data directory: \n"
            f"directory: {REAL_DIR}\n"
            f"Pattern: {REAL_FILE_PATTERN}"
        )

    print("\nSearching for real-data files")
    print("-" * 70)
    print(f"directory: {REAL_DIR}")
    print(f"Matched {len(files)} real trajectories:")

    for index, file_path in enumerate(files):
        print(f"  [{index:02d}] {file_path.name}")

    if len(files) < 2:
        print(
            "\nWarning: only one real trajectory is available; "
            "between-trajectory variability cannot be estimated.\n"
            "Leave-one-out averaging is unavailable; "
            "standard deviation will be NaN."
        )

    return files


def resample_curvature_frames(curvature, target_frames):
    frame_count = curvature.shape[0]
    marker_count = curvature.shape[1]

    if frame_count == target_frames:
        return curvature.copy()

    source_positions = np.linspace(0.0, 1.0, frame_count)
    target_positions = np.linspace(0.0, 1.0, target_frames)

    result = np.full((target_frames, marker_count), np.nan, dtype=float)

    for marker_index in range(marker_count):
        column = curvature[:, marker_index]
        valid = np.isfinite(column)

        if np.count_nonzero(valid) < 2:
            continue

        result[:, marker_index] = np.interp(
            target_positions, source_positions[valid], column[valid]
        )

    return result


def align_curvature_trajectories(curvature_list, names):
    frame_counts = [curvature.shape[0] for curvature in curvature_list]
    marker_counts = {curvature.shape[1] for curvature in curvature_list}

    if len(marker_counts) != 1:
        raise ValueError(f"Real trajectories have inconsistent marker counts: {marker_counts}")

    print("\nAligning real trajectory frame counts")
    print("-" * 70)

    for index, name in enumerate(names):
        print(f"  [{index:02d}] {name}: {frame_counts[index]} frames")

    minimum_frames = min(frame_counts)

    if len(set(frame_counts)) != 1:
        print("\nWarning: real trajectories have inconsistent frame counts.")

    if REAL_TRAJECTORY_ALIGN_MODE == "truncate":
        target_frames = minimum_frames

        print(f"Alignment: truncate to {target_frames} frames")

        aligned = [curvature[:target_frames] for curvature in curvature_list]
    elif REAL_TRAJECTORY_ALIGN_MODE == "resample":
        if REAL_TRAJECTORY_RESAMPLE_FRAMES is None:
            target_frames = minimum_frames
        else:
            target_frames = int(REAL_TRAJECTORY_RESAMPLE_FRAMES)

        print(f"Alignment: linearly resample to {target_frames} frames")

        aligned = [
            resample_curvature_frames(curvature, target_frames) for curvature in curvature_list
        ]
    elif REAL_TRAJECTORY_ALIGN_MODE == "dtw":
        reference_index = REAL_ANIMATION_REFERENCE_INDEX

        if not (0 <= reference_index < len(curvature_list)):
            reference_index = 0

        reference = curvature_list[reference_index]
        target_frames = reference.shape[0]

        print(
            "Alignment: DTW-warp to the reference trajectory "
            f"{names[reference_index]} time axis"
            f"({target_frames} frames )"
        )

        aligned = []

        for index, curvature in enumerate(curvature_list):
            if index == reference_index:
                aligned.append(curvature.copy())
                continue

            aligned.append(warp_curvature_to_reference(curvature, reference))
    else:
        raise ValueError(
            "REAL_TRAJECTORY_ALIGN_MODE must be "
            "'truncate', 'resample', or 'dtw'; "
            f"got: {REAL_TRAJECTORY_ALIGN_MODE}"
        )

    stacked = np.stack(aligned, axis=0)

    print(f"Stacked result: {stacked.shape} (trajectories, frames, markers)")

    return stacked


def align_curvature_frame_count(real_curvature, sim_curvature):
    real_frame_count = real_curvature.shape[0]
    sim_frame_count = sim_curvature.shape[0]
    common_frame_count = min(real_frame_count, sim_frame_count)

    if real_frame_count != sim_frame_count:
        print("\nWarning: mean real and simulation frame counts differ")
        print("-" * 70)
        print(f"Mean real Frame count: {real_frame_count}")
        print(f"simulation Frame count: {sim_frame_count}")
        print(f"Using the first {common_frame_count} frames for comparison")

    return (real_curvature[:common_frame_count], sim_curvature[:common_frame_count])


def load_all_real_curvature_trajectories(config_data, vertex_type):
    real_files = find_real_json_files()
    names = []
    curvatures = []
    positions_list = []
    binding_rows_list = []

    for index, file_path in enumerate(real_files):
        print("\n" + "=" * 70)
        print(f"real trajectory [{index:02d}] {file_path.name}")
        print("=" * 70)

        data = load_json(file_path)
        (raw_positions, marker_names) = load_real_markers(data)

        (bound_positions, _, binding_rows, _) = bind_markers_to_config(
            positions=raw_positions,
            marker_names=marker_names,
            config_positions=config_data["translations"],
            label=f"Ground Truth [{file_path.stem}]",
        )

        for row in binding_rows:
            row["source_file"] = file_path.name

        curvature = compute_all_curvatures(
            positions=bound_positions, faces=config_data["faces"], vertex_type=vertex_type
        )

        names.append(file_path.stem)
        curvatures.append(curvature)
        positions_list.append(bound_positions)
        binding_rows_list.extend(binding_rows)

    reference_index = REAL_ANIMATION_REFERENCE_INDEX

    if not (0 <= reference_index < len(real_files)):
        print(
            "\nWarning: "
            "REAL_ANIMATION_REFERENCE_INDEX "
            f"={reference_index} is out of range; "
            "using the first trajectory instead."
        )

        reference_index = 0

    return {
        "files": real_files,
        "names": names,
        "curvatures": curvatures,
        "positions_list": positions_list,
        "binding_rows": binding_rows_list,
        "reference_index": reference_index,
        "reference_name": names[reference_index],
        "reference_positions": positions_list[reference_index],
    }


def compute_mean_real_curvature(stacked):
    mean_curvature = safe_nanmean(stacked, axis=0)
    std_curvature = safe_nanstd(stacked, axis=0)
    valid_count = np.sum(np.isfinite(stacked), axis=0)
    empty_cells = int(np.count_nonzero(valid_count == 0))

    print("\nMean real curvature trajectory")
    print("-" * 70)
    print(f"Trajectory count: {stacked.shape[0]}")
    print(f"Frame count: {stacked.shape[1]}")
    print(f"Marker count: {stacked.shape[2]}")
    print(f"Mean trajectory count per cell: {float(np.mean(valid_count)):.4f}")

    if empty_cells > 0:
        print(
            f"Warning: {empty_cells} cells"
            "(frame, marker) cells across all trajectories"
            "contain only NaN values; the mean is NaN."
        )

    print(
        "Mean curvature standard deviation across trajectories: "
        f"{float(safe_nanmean(std_curvature)):.10f}"
    )

    return {"mean": mean_curvature, "std": std_curvature, "valid_count": valid_count}


def compute_leave_one_out_mean(stacked, exclude_index):
    if stacked.shape[0] <= 1:
        return safe_nanmean(stacked, axis=0)

    kept = np.delete(stacked, exclude_index, axis=0)

    return safe_nanmean(kept, axis=0)


def evaluate_real_trajectories(stacked, names, mean_curvature, config_data):
    trajectory_count = stacked.shape[0]
    frame_count = stacked.shape[1]

    print("\n")
    print("=" * 70)
    print(
        "Deviation of each real trajectory from the mean trajectory"
        " (real baseline, C-1 vector-norm method)"
    )
    print("=" * 70)

    rows = []
    selected_metrics_list = []
    selected_dtw_list = []

    for index in range(trajectory_count):
        leave_one_out_mean = compute_leave_one_out_mean(stacked, index)

        full_metrics = compute_error_metrics(
            real_curvature=mean_curvature,
            sim_curvature=stacked[index],
            corner=config_data["corner"],
            edge=config_data["edge"],
            inner=config_data["inner"],
        )

        leave_one_out_metrics = compute_error_metrics(
            real_curvature=leave_one_out_mean,
            sim_curvature=stacked[index],
            corner=config_data["corner"],
            edge=config_data["edge"],
            inner=config_data["inner"],
        )

        if REAL_BASELINE_LEAVE_ONE_OUT:
            selected = leave_one_out_metrics
        else:
            selected = full_metrics

        selected_metrics_list.append(selected)

        row = {
            "trajectory": names[index],
            "frames": int(frame_count),
            "rmse": float(selected["rmse_vector_norm"]),
            "mean_norm": float(selected["mean_vector_norm"]),
            "rmse_vs_loo_mean": float(leave_one_out_metrics["rmse_vector_norm"]),
            "rmse_vs_full_mean": float(full_metrics["rmse_vector_norm"]),
        }

        for group_name, group_result in selected["group_metrics"].items():
            row[f"{group_name}_rmse"] = float(group_result["rmse_vector_norm"])

        if COMPUTE_DTW_METRICS:
            full_dtw = compute_dtw_metrics(
                real_curvature=mean_curvature,
                sim_curvature=stacked[index],
                corner=config_data["corner"],
                edge=config_data["edge"],
                inner=config_data["inner"],
            )

            leave_one_out_dtw = compute_dtw_metrics(
                real_curvature=leave_one_out_mean,
                sim_curvature=(stacked[index]),
                corner=config_data["corner"],
                edge=config_data["edge"],
                inner=config_data["inner"],
            )

            if REAL_BASELINE_LEAVE_ONE_OUT:
                selected_dtw = leave_one_out_dtw
            else:
                selected_dtw = full_dtw

            selected_dtw_list.append(selected_dtw)

            row["dtw"] = float(selected_dtw["dtw_mean_vector_norm"])
            row["dtw_rmse"] = float(selected_dtw["dtw_rmse_vector_norm"])
            row["dtw_distance"] = float(selected_dtw["dtw_distance"])
            row["path_length"] = int(selected_dtw["path_length"])
            row["dtw_warp_amount"] = float(selected_dtw["dtw_warp_amount"])
            row["dtw_vs_loo_mean"] = float(leave_one_out_dtw["dtw_mean_vector_norm"])
            row["dtw_vs_full_mean"] = float(full_dtw["dtw_mean_vector_norm"])

            for group_name, group_result in selected_dtw["group_dtw"].items():
                row[f"{group_name}_dtw"] = float(group_result["dtw_mean_vector_norm"])

        rows.append(row)

        message = f"  [{index:02d}] {names[index]}: RMSE={row['rmse']:.10f}"

        if COMPUTE_DTW_METRICS:
            message += f"  DTW={row['dtw']:.10f}"

        print(message)

    statistics = {
        "reference_mode": "leave_one_out" if REAL_BASELINE_LEAVE_ONE_OUT else "include_self",
        "trajectory_count": int(trajectory_count),
        "frames": int(frame_count),
    }

    statistic_keys = [
        ("rmse", "rmse_vector_norm"),
        ("mean_norm", "mean_vector_norm"),
        ("rmse_vs_loo_mean", "rmse_vs_loo_mean"),
        ("rmse_vs_full_mean", "rmse_vs_full_mean"),
    ]

    if COMPUTE_DTW_METRICS:
        statistic_keys += [
            ("dtw", "dtw_mean_vector_norm"),
            ("dtw_rmse", "dtw_rmse_vector_norm"),
            ("dtw_warp_amount", "dtw_warp_amount"),
            ("dtw_vs_loo_mean", "dtw_vs_loo_mean"),
            ("dtw_vs_full_mean", "dtw_vs_full_mean"),
        ]

    for group_name in ["corner", "edge", "inner"]:
        if f"{group_name}_rmse" in rows[0]:
            statistic_keys.append((f"{group_name}_rmse", f"{group_name}_rmse_vector_norm"))

        if f"{group_name}_dtw" in rows[0]:
            statistic_keys.append((f"{group_name}_dtw", f"{group_name}_dtw_vector_norm"))

    for row_key, stat_key in statistic_keys:
        values = np.array([row[row_key] for row in rows], dtype=float)
        statistics[f"{stat_key}_mean"] = float(safe_nanmean(values))
        statistics[f"{stat_key}_std"] = safe_nanstd(values)
        statistics[f"{stat_key}_min"] = float(np.nanmin(values))
        statistics[f"{stat_key}_max"] = float(np.nanmax(values))

    frame_norm_stack = np.stack(
        [metrics["frame_vector_norm"] for metrics in selected_metrics_list], axis=0
    )

    marker_rmse_stack = np.stack(
        [metrics["marker_rmse"] for metrics in selected_metrics_list], axis=0
    )

    baseline = {
        "rows": rows,
        "statistics": statistics,
        "metrics_list": selected_metrics_list,
        "frame_vector_norm_mean": safe_nanmean(frame_norm_stack, axis=0),
        "frame_vector_norm_std": safe_nanstd(frame_norm_stack, axis=0),
        "marker_rmse_mean": safe_nanmean(marker_rmse_stack, axis=0),
        "marker_rmse_std": safe_nanstd(marker_rmse_stack, axis=0),
    }

    if COMPUTE_DTW_METRICS:
        baseline["dtw_list"] = selected_dtw_list

    print("\nReal baseline summary (C-1 vector-norm method)")
    print("-" * 70)
    print(f"Reference method: {statistics['reference_mode']}")
    print(f"Trajectory count: {statistics['trajectory_count']}")
    print(
        f"RMSE mean ± standard deviation: "
        f"{statistics['rmse_vector_norm_mean']:.10f}"
        f" ± "
        f"{statistics['rmse_vector_norm_std']:.10f}"
    )
    print(
        f"RMSE range: "
        f"{statistics['rmse_vector_norm_min']:.10f}"
        f" ~ "
        f"{statistics['rmse_vector_norm_max']:.10f}"
    )

    if COMPUTE_DTW_METRICS:
        print(
            f"DTW mean ± standard deviation: "
            f"{statistics['dtw_mean_vector_norm_mean']:.10f}"
            f" ± "
            f"{statistics['dtw_mean_vector_norm_std']:.10f}"
        )
        print(
            f"DTW range: "
            f"{statistics['dtw_mean_vector_norm_min']:.10f}"
            f" ~ "
            f"{statistics['dtw_mean_vector_norm_max']:.10f}"
        )
        print(f"Mean temporal warping amount: {statistics['dtw_warp_amount_mean']:.4f} frames")

    return baseline


# Dynamic time warping (DTW)
def compute_dtw_local_cost(sim_curvature, real_curvature, columns=None):
    if columns is not None:
        columns = np.asarray(columns, dtype=int)
        sim_curvature = sim_curvature[:, columns]
        real_curvature = real_curvature[:, columns]

    sim_frames = sim_curvature.shape[0]
    real_frames = real_curvature.shape[0]

    if max(sim_frames, real_frames) > DTW_FRAME_WARNING:
        print(
            f"Note: DTW matrix size is "
            f"{sim_frames}×{real_frames} ; "
            "computation may be slow.\n"
            "Set DTW_BAND_RATIO to reduce computation time."
        )

    cost = np.empty((sim_frames, real_frames), dtype=float)
    marker_count = sim_curvature.shape[1]

    for frame_index in range(sim_frames):
        difference = sim_curvature[frame_index][None, :] - real_curvature

        if DTW_LOCAL_COST == "squared":
            cost[frame_index] = safe_nanmean(difference**2, axis=1)
        elif DTW_LOCAL_COST == "absolute":
            cost[frame_index] = safe_nanmean(np.abs(difference), axis=1)
        elif DTW_LOCAL_COST == "euclidean":
            # Compute the Euclidean distance for each frame.
            cost[frame_index] = np.sqrt(safe_nanmean(difference**2, axis=1) * marker_count)
        elif DTW_LOCAL_COST == "sum_absolute":
            cost[frame_index] = safe_nanmean(np.abs(difference), axis=1) * marker_count
        else:
            raise ValueError(
                "DTW_LOCAL_COST must be "
                "'euclidean' or 'sum_absolute' or "
                "'squared' or 'absolute'; "
                f"got: {DTW_LOCAL_COST}"
            )

    invalid = ~np.isfinite(cost)
    invalid_count = int(np.count_nonzero(invalid))

    if invalid_count > 0:
        finite_values = cost[~invalid]
        replacement = float(np.max(finite_values)) if finite_values.size > 0 else 0.0
        cost[invalid] = replacement

        print(
            f"Warning: the DTW cost matrix contains "
            f"{invalid_count} cells containing only NaN values; "
            f"replaced with {replacement:.10f}."
        )

    return cost, invalid_count


def compute_dtw_path(cost, band_ratio=None):
    sim_frames = cost.shape[0]
    real_frames = cost.shape[1]

    if band_ratio is None:
        band = None
    else:
        band = max(1, int(round(float(band_ratio) * max(sim_frames, real_frames))))

    infinity = float("inf")

    accumulated = np.full((sim_frames + 1, real_frames + 1), infinity, dtype=float)

    accumulated[0, 0] = 0.0
    previous_row = accumulated[0].tolist()
    slope = real_frames / sim_frames if sim_frames > 0 else 1.0

    for i in range(1, sim_frames + 1):
        cost_row = cost[i - 1].tolist()
        current_row = [infinity] * (real_frames + 1)

        if band is None:
            j_start = 1
            j_end = real_frames
        else:
            center = int(round((i - 1) * slope)) + 1

            j_start = max(1, center - band)

            j_end = min(real_frames, center + band)

        for j in range(j_start, j_end + 1):
            best = previous_row[j]
            diagonal = previous_row[j - 1]

            if diagonal < best:
                best = diagonal

            left = current_row[j - 1]

            if left < best:
                best = left

            if best == infinity:
                continue

            current_row[j] = cost_row[j - 1] + best

        accumulated[i] = current_row
        previous_row = current_row

    total_cost = float(accumulated[sim_frames, real_frames])

    if not np.isfinite(total_cost):
        raise ValueError(
            "DTW band is too narrow to connect the start and end points.\n"
            "Increase DTW_BAND_RATIO or set it to None."
        )

    path = []
    i = sim_frames
    j = real_frames

    while i > 0 and j > 0:
        path.append((i - 1, j - 1))

        options = (accumulated[i - 1, j - 1], accumulated[i - 1, j], accumulated[i, j - 1])

        step = int(np.argmin(options))

        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1

    path.reverse()

    return (np.array(path, dtype=int), total_cost)


def evaluate_dtw_along_path(real_curvature, sim_curvature, path, corner, edge, inner):
    sim_indices = path[:, 0]
    real_indices = path[:, 1]
    aligned_difference = sim_curvature[sim_indices] - real_curvature[real_indices]
    squared = aligned_difference**2

    results = {
        "path": path,
        "path_length": int(path.shape[0]),
        "aligned_difference": aligned_difference,
        "dtw_mae": float(safe_nanmean(np.abs(aligned_difference))),
        "dtw_rmse": float(np.sqrt(safe_nanmean(squared))),
        "dtw_signed_mean": float(safe_nanmean(aligned_difference)),
        "step_mae": safe_nanmean(np.abs(aligned_difference), axis=1),
        "step_rmse": np.sqrt(safe_nanmean(squared, axis=1)),
        "marker_dtw_mae": safe_nanmean(np.abs(aligned_difference), axis=0),
        "marker_dtw_rmse": np.sqrt(safe_nanmean(squared, axis=0)),
    }

    sim_frames = sim_curvature.shape[0]
    real_frames = real_curvature.shape[0]
    slope = sim_frames / real_frames if real_frames > 0 else 1.0
    diagonal_reference = real_indices.astype(float) * slope
    time_shift = sim_indices.astype(float) - diagonal_reference
    results["dtw_mean_time_shift"] = float(np.mean(time_shift))
    results["dtw_max_time_shift"] = float(np.max(np.abs(time_shift)))
    results["dtw_warp_amount"] = float(np.mean(np.abs(time_shift)))
    group_dtw = {}

    for group_name, indices in [("corner", corner), ("edge", edge), ("inner", inner)]:
        if len(indices) == 0:
            continue

        group_difference = aligned_difference[:, indices]

        group_dtw[group_name] = {
            "dtw_mae": float(safe_nanmean(np.abs(group_difference))),
            "dtw_rmse": float(np.sqrt(safe_nanmean(group_difference**2))),
        }

        group_dtw[group_name].update(compute_vector_norm_metrics(group_difference, prefix="dtw_"))

    results["group_dtw"] = group_dtw

    results.update(compute_vector_norm_metrics(aligned_difference, prefix="dtw_"))

    return results


def compute_independent_marker_dtw(real_curvature, sim_curvature):
    marker_count = real_curvature.shape[1]
    distances = np.full(marker_count, np.nan, dtype=float)
    shifts = np.full(marker_count, np.nan, dtype=float)

    for marker_index in range(marker_count):
        columns = np.array([marker_index], dtype=int)
        cost, _ = compute_dtw_local_cost(sim_curvature, real_curvature, columns=columns)

        try:
            path, total_cost = compute_dtw_path(cost, DTW_BAND_RATIO)
        except ValueError:
            continue

        distances[marker_index] = total_cost / path.shape[0]
        slope = sim_curvature.shape[0] / real_curvature.shape[0]
        shifts[marker_index] = float(np.mean(path[:, 0] - path[:, 1] * slope))

    return {"independent_dtw_normalized": distances, "independent_dtw_time_shift": shifts}


def compute_dtw_metrics(real_curvature, sim_curvature, corner, edge, inner):
    cost, invalid_count = compute_dtw_local_cost(sim_curvature, real_curvature)
    path, total_cost = compute_dtw_path(cost, DTW_BAND_RATIO)

    results = evaluate_dtw_along_path(
        real_curvature=real_curvature,
        sim_curvature=sim_curvature,
        path=path,
        corner=corner,
        edge=edge,
        inner=inner,
    )

    results["dtw_distance"] = float(total_cost)
    results["dtw_normalized_distance"] = float(total_cost / max(path.shape[0], 1))
    results["dtw_local_cost_mode"] = DTW_LOCAL_COST
    results["dtw_band_ratio"] = DTW_BAND_RATIO
    results["dtw_invalid_cost_cells"] = invalid_count

    if DTW_PER_MARKER_INDEPENDENT:
        results.update(compute_independent_marker_dtw(real_curvature, sim_curvature))

    return results


def warp_curvature_to_reference(curvature, reference):
    cost, _ = compute_dtw_local_cost(curvature, reference)
    path, _ = compute_dtw_path(cost, DTW_BAND_RATIO)
    frame_count = reference.shape[0]
    marker_count = curvature.shape[1]
    accumulator = np.zeros((frame_count, marker_count), dtype=float)
    counts = np.zeros((frame_count, marker_count), dtype=float)

    for source_index, reference_index in path:
        values = curvature[source_index]
        valid = np.isfinite(values)

        accumulator[reference_index, valid] += values[valid]

        counts[reference_index, valid] += 1.0

    with np.errstate(invalid="ignore", divide="ignore"):
        warped = accumulator / counts

    warped[counts == 0] = np.nan

    return warped


# Trajectory and error plots
def plot_mean_trajectory_comparison(real_trajectory_stack, results, state_label, output_filename):
    real_squared = np.square(np.asarray(real_trajectory_stack, dtype=float))
    real_valid_count = np.sum(np.isfinite(real_trajectory_stack), axis=2)
    real_scalar_trajectories = np.sqrt(np.nansum(real_squared, axis=2))
    real_scalar_trajectories[real_valid_count == 0] = np.nan
    real_scalar_mean = safe_nanmean(real_scalar_trajectories, axis=0)

    if real_scalar_trajectories.shape[0] > 1:
        real_scalar_std = safe_nanstd(real_scalar_trajectories, axis=0, ddof=RMSE_STD_DDOF)
    else:
        real_scalar_std = np.zeros_like(real_scalar_mean)

    print("\nMean-trajectory plotting diagnostics")
    print("-" * 70)
    print(f"Real curvature stack shape: {np.shape(real_trajectory_stack)}")
    print(
        "Range of per-frame real curvature-vector L2 norms: "
        f"{np.nanmin(real_scalar_trajectories):.10e} ~ "
        f"{np.nanmax(real_scalar_trajectories):.10e}"
    )

    if not outputs.SAVE_TRAJECTORY_PLOT:
        return

    real_frames = np.arange(len(real_scalar_mean)) / DEFAULT_FPS
    lower = real_scalar_mean - real_scalar_std
    upper = real_scalar_mean + real_scalar_std

    plt.figure(figsize=(6, 6))
    plt.plot(
        real_frames,
        real_scalar_mean,
        "o-",
        color="red",
        linewidth=1.8,
        markersize=3,
        label="Real mean",
    )
    plt.fill_between(real_frames, lower, upper, color="red", alpha=0.20, label="Real ±1σ")

    for label, metrics in results:
        sim_trajectory = metrics.get("_aligned_sim_trajectory")
        if sim_trajectory is None:
            continue

        sim_squared = np.square(np.asarray(sim_trajectory, dtype=float))
        sim_valid_count = np.sum(np.isfinite(sim_trajectory), axis=1)
        sim_scalar = np.sqrt(np.nansum(sim_squared, axis=1))
        sim_scalar[sim_valid_count == 0] = np.nan
        plt.plot(
            np.arange(len(sim_scalar)) / DEFAULT_FPS,
            sim_scalar,
            "o-",
            color=SIMULATOR_COLORS[label],
            linewidth=1.5,
            markersize=3,
            label=label,
        )

    plt.xlabel("t(s)", fontweight="bold")
    plt.ylabel("K", fontweight="bold")
    plt.title("textile stretching\n(K-t)", fontweight="bold")
    plt.grid(True, alpha=0.3)
    plt.legend()
    finalize_static_plot(OUTPUT_DIR / output_filename)


def finalize_static_plot(file_path):
    plt.tight_layout()

    plt.savefig(file_path, dpi=PLOT_DPI, bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def plot_frame_error_comparison(results, real_baseline=None):
    plt.figure(figsize=(12, 6))

    if real_baseline is not None:
        baseline_mean = real_baseline["frame_vector_norm_mean"]
        baseline_std = real_baseline["frame_vector_norm_std"]
        baseline_frames = np.arange(len(baseline_mean))
        lower = baseline_mean - baseline_std
        upper = baseline_mean + baseline_std
        lower = np.where(np.isfinite(lower), np.maximum(lower, 0.0), np.nan)

        plt.fill_between(
            baseline_frames,
            lower,
            upper,
            color="gray",
            alpha=0.25,
            label="Real trajectories ±1 std",
        )

        plt.plot(
            baseline_frames,
            baseline_mean,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="Real trajectories mean",
        )

    for label, metrics in results:
        values = metrics["frame_vector_norm"]

        plt.plot(
            np.arange(len(values)),
            values,
            color=SIMULATOR_COLORS[label],
            label=label,
            linewidth=1.5,
        )

    plt.xlabel("Frame")
    plt.ylabel("Curvature Difference Vector Norm")
    plt.title("Per-Frame Gaussian Curvature Error")
    plt.grid(True, alpha=0.3)
    plt.legend()

    finalize_static_plot(OUTPUT_DIR / "gaussian_curvature_frame_error.png")


def plot_marker_error_comparison(results, real_baseline=None):
    marker_count = len(results[0][1]["marker_rmse"])
    marker_indices = np.arange(marker_count)
    series = [(label, metrics["marker_rmse"], None) for label, metrics in results]

    if real_baseline is not None:
        series.append(
            (
                "Real trajectories (mean±std)",
                real_baseline["marker_rmse_mean"],
                real_baseline["marker_rmse_std"],
            )
        )

    count = len(series)
    width = 0.8 / count

    plt.figure(figsize=(14, 6))

    for index, (label, values, errors) in enumerate(series):
        offset = (index - (count - 1) / 2.0) * width
        is_baseline = errors is not None

        plt.bar(
            marker_indices + offset,
            values,
            width=width,
            yerr=errors,
            capsize=2 if is_baseline else 0,
            color=("gray" if is_baseline else SIMULATOR_COLORS[label]),
            label=label,
        )

    plt.xlabel("Configuration Marker Index")
    plt.ylabel("Gaussian Curvature RMSE")
    plt.title("Marker-wise Gaussian Curvature Error")
    plt.xticks(marker_indices)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()

    finalize_static_plot(OUTPUT_DIR / "gaussian_curvature_marker_rmse.png")


def plot_group_error_comparison(results, real_baseline=None):
    group_names = ["corner", "edge", "inner"]

    valid_groups = [
        name
        for name in group_names
        if all(name in metrics["group_metrics"] for _, metrics in results)
    ]

    if not valid_groups:
        return

    x_positions = np.arange(len(valid_groups))
    series = []

    for label, metrics in results:
        series.append(
            (
                label,
                [metrics["group_metrics"][name]["rmse_vector_norm"] for name in valid_groups],
                None,
            )
        )

    if real_baseline is not None:
        statistics = real_baseline["statistics"]
        means = []
        errors = []

        for name in valid_groups:
            key = f"{name}_rmse_vector_norm"

            means.append(statistics.get(f"{key}_mean", np.nan))

            errors.append(statistics.get(f"{key}_std", np.nan))

        series.append(("Real trajectories (mean±std)", means, errors))

    count = len(series)
    width = 0.8 / count

    plt.figure(figsize=(10, 6))

    for index, (label, values, errors) in enumerate(series):
        offset = (index - (count - 1) / 2.0) * width
        is_baseline = errors is not None

        plt.bar(
            x_positions + offset,
            values,
            width=width,
            yerr=errors,
            capsize=3 if is_baseline else 0,
            color=("gray" if is_baseline else SIMULATOR_COLORS[label]),
            label=label,
        )

    plt.xticks(x_positions, valid_groups)
    plt.xlabel("Marker Type")
    plt.ylabel("Gaussian Curvature RMSE")
    plt.title("Gaussian Curvature Error by Marker Type")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()

    finalize_static_plot(OUTPUT_DIR / "gaussian_curvature_group_rmse.png")


def plot_real_baseline_rmse(real_baseline, results=None):
    plot_baseline_metric(
        real_baseline=real_baseline,
        results=results,
        row_key="rmse",
        statistic_key="rmse_vector_norm",
        metric_reader=(lambda metrics: metrics["rmse_vector_norm"]),
        y_label="Gaussian Curvature RMSE",
        title="Real Trajectory Spread vs Simulator RMSE",
        file_name="real_baseline_rmse.png",
    )


def plot_baseline_metric(
    real_baseline, results, row_key, statistic_key, metric_reader, y_label, title, file_name
):
    rows = real_baseline["rows"]
    statistics = real_baseline["statistics"]
    mean_key = f"{statistic_key}_mean"

    if mean_key not in statistics:
        return

    names = [row["trajectory"] for row in rows]
    values = np.array([row[row_key] for row in rows], dtype=float)
    x_positions = np.arange(len(values))

    plt.figure(figsize=(max(9, len(values) * 0.9), 6))

    plt.bar(x_positions, values, width=0.6, color="gray", label=("Real trajectory vs mean"))

    mean_value = statistics[mean_key]
    std_value = statistics[f"{statistic_key}_std"]

    plt.axhline(
        mean_value, color="black", linestyle="--", linewidth=1.2, label=f"Mean = {mean_value:.6f}"
    )

    if np.isfinite(std_value):
        plt.fill_between(
            [-0.5, len(values) - 0.5],
            mean_value - std_value,
            mean_value + std_value,
            color="black",
            alpha=0.10,
            label=f"±1 std = {std_value:.6f}",
        )

    if results is not None:
        for label, metrics in results:
            value = metric_reader(metrics)

            if value is None:
                continue

            plt.axhline(value, color=SIMULATOR_COLORS[label], linewidth=1.4, label=label)

    plt.xticks(x_positions, names, rotation=45, ha="right")

    plt.xlim(-0.5, len(values) - 0.5)

    plt.xlabel("Real Trajectory")
    plt.ylabel(y_label)
    plt.title(f"{title} ({statistics['reference_mode']})")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()

    finalize_static_plot(OUTPUT_DIR / file_name)


def plot_real_baseline_dtw(real_baseline, results=None):
    plot_baseline_metric(
        real_baseline=real_baseline,
        results=results,
        row_key="dtw",
        statistic_key="dtw_mean_vector_norm",
        metric_reader=(
            lambda metrics: metrics["dtw"]["dtw_mean_vector_norm"] if "dtw" in metrics else None
        ),
        y_label="Gaussian Curvature DTW",
        title="Real Trajectory Spread vs Simulator DTW",
        file_name="real_baseline_dtw.png",
    )


def plot_dtw_alignment_paths(results):
    entries = []

    for label, metrics in results:
        if "dtw" not in metrics:
            continue

        entries.append((metrics["dtw"], label, SIMULATOR_COLORS[label]))

    if not entries:
        return

    plt.figure(figsize=(8, 8))

    limit = 0

    for dtw, label, color in entries:
        path = dtw["path"]

        plt.plot(
            path[:, 1],
            path[:, 0],
            color=color,
            linewidth=1.5,
            label=f"{label} (shift={dtw['dtw_mean_time_shift']:+.2f})",
        )

        limit = max(limit, int(path[:, 1].max()), int(path[:, 0].max()))

    plt.plot([0, limit], color="black", linestyle="--", linewidth=1.0, label="No warping")

    plt.xlabel("Mean Real Trajectory Frame")
    plt.ylabel("Simulation Frame")
    plt.title("DTW Warping Path")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.gca().set_aspect("equal", adjustable="box")

    finalize_static_plot(OUTPUT_DIR / "dtw_warping_path.png")


# Marker animation
def calculate_animation_frame_indices(total_frames, max_frames):
    if total_frames <= 0:
        raise ValueError("Animation data contains no valid frames.")

    if max_frames is None or total_frames <= max_frames:
        return np.arange(total_frames, dtype=int)

    indices = np.linspace(0, total_frames - 1, max_frames)
    indices = np.round(indices).astype(int)

    return np.unique(indices)


def calculate_fixed_axis_limits(positions, margin_ratio):
    valid_mask = np.all(np.isfinite(positions), axis=2)
    valid_points = positions[valid_mask]

    if valid_points.size == 0:
        raise ValueError("Animation contains no valid coordinates.")

    xyz_min = np.min(valid_points, axis=0)
    xyz_max = np.max(valid_points, axis=0)
    center = (xyz_min + xyz_max) / 2.0
    coordinate_ranges = xyz_max - xyz_min
    maximum_range = float(np.max(coordinate_ranges))

    if maximum_range < EPS:
        maximum_range = 1.0

    half_range = (maximum_range / 2.0) * (1.0 + margin_ratio)

    return (
        (center[0] - half_range, center[0] + half_range),
        (center[1] - half_range, center[1] + half_range),
        (center[2] - half_range, center[2] + half_range),
    )


def extract_unique_mesh_edges(faces):
    unique_edges = set()

    for face in faces:
        i, j, k = map(int, face)

        unique_edges.add(tuple(sorted((i, j))))
        unique_edges.add(tuple(sorted((j, k))))
        unique_edges.add(tuple(sorted((k, i))))

    return sorted(unique_edges)


def create_3d_marker_animation(
    positions, faces, output_file, title, fps=15, max_frames=300, draw_faces=True
):
    positions = np.asarray(positions, dtype=float)
    faces = np.asarray(faces, dtype=int)
    output_file = Path(output_file)

    if positions.ndim != 3:
        raise ValueError("positions must be a three-dimensional array: (frames, markers, 3)")

    if positions.shape[2] != 3:
        raise ValueError("The last dimension of positions must be 3.")

    total_frames = positions.shape[0]
    marker_count = positions.shape[1]
    frame_indices = calculate_animation_frame_indices(total_frames, max_frames)
    selected_positions = positions[frame_indices]

    (x_limits, y_limits, z_limits) = calculate_fixed_axis_limits(
        selected_positions, ANIMATION_MARGIN_RATIO
    )

    unique_edges = extract_unique_mesh_edges(faces)
    figure = plt.figure(figsize=(9, 8))
    axis = figure.add_subplot(111, projection="3d")

    def configure_axis():
        axis.set_xlim(x_limits)
        axis.set_ylim(y_limits)
        axis.set_zlim(z_limits)

        axis.set_xlabel("X")
        axis.set_ylabel("Y")
        axis.set_zlabel("Z")

        axis.view_init(elev=ANIMATION_ELEVATION, azim=ANIMATION_AZIMUTH)

        try:
            axis.set_box_aspect((1, 1, 1))
        except AttributeError:
            pass

    def update(animation_frame_index):
        axis.clear()
        configure_axis()

        original_frame_index = int(frame_indices[animation_frame_index])
        current_points = positions[original_frame_index]

        if ANIMATION_SHOW_FRAME_NUMBER:
            axis.set_title(f"{title}\nFrame {original_frame_index} / {total_frames - 1}")
        else:
            axis.set_title(title)

        valid_point_mask = np.all(np.isfinite(current_points), axis=1)
        valid_points = current_points[valid_point_mask]

        if len(valid_points) > 0:
            axis.scatter(
                valid_points[:, 0],
                valid_points[:, 1],
                valid_points[:, 2],
                s=ANIMATION_POINT_SIZE,
                depthshade=True,
            )

        if draw_faces:
            for index_a, index_b in unique_edges:
                point_a = current_points[index_a]
                point_b = current_points[index_b]

                if not (np.all(np.isfinite(point_a)) and np.all(np.isfinite(point_b))):
                    continue

                axis.plot(
                    [point_a[0], point_b[0]],
                    [point_a[1], point_b[1]],
                    [point_a[2], point_b[2]],
                    linewidth=0.8,
                    alpha=0.5,
                )

        for marker_index in range(marker_count):
            point = current_points[marker_index]

            if not np.all(np.isfinite(point)):
                continue

            axis.text(
                point[0],
                point[1],
                point[2],
                str(marker_index),
                fontsize=ANIMATION_TEXT_SIZE,
                horizontalalignment="left",
                verticalalignment="bottom",
            )

        axis.text2D(
            0.02, 0.02, f"Point labels: configuration indices 0-{marker_count - 1}",
            transform=axis.transAxes, fontsize=9,
        )

        return []

    animation = FuncAnimation(
        figure, update, frames=len(frame_indices), interval=1000.0 / fps, blit=False, repeat=True
    )

    writer = PillowWriter(fps=fps)

    print("\nGenerating 3D temporal animation")
    print("-" * 70)
    print(f"Name: {title}")
    print(f"Original Frame count: {total_frames}")
    print(f"Output animation Frame count: {len(frame_indices)}")
    print(f"Output path: {output_file}")

    animation.save(output_file, writer=writer, dpi=ANIMATION_DPI)

    plt.close(figure)

    print(f"Animation generated: {output_file}")


# Pixel mapping and curvature heatmaps
def create_marker_to_pixel_mapping(config_positions, rows=7, cols=7):
    config_positions = np.asarray(config_positions, dtype=float)

    if config_positions.ndim != 2 or config_positions.shape[1] != 3:
        raise ValueError("config_positions must be a (markers, 3) array.")

    if not np.all(np.isfinite(config_positions)):
        raise ValueError("Marker coordinates in the configuration contain NaN or infinite values.")

    marker_count = config_positions.shape[0]
    pixel_count = rows * cols

    if marker_count > pixel_count:
        raise ValueError(
            f"Marker count {marker_count} exceeds "
            f"the pixel count {pixel_count} for a {rows}×{cols} grid."
        )

    y_values = config_positions[:, 1]
    z_values = config_positions[:, 2]
    y_min = float(np.min(y_values))
    y_max = float(np.max(y_values))
    z_min = float(np.min(z_values))
    z_max = float(np.max(z_values))
    y_range = y_max - y_min
    z_range = z_max - z_min

    if y_range < EPS:
        y_range = 1.0

    if z_range < EPS:
        z_range = 1.0

    normalized_cols = (y_values - y_min) / y_range * (cols - 1)
    normalized_rows = (z_max - z_values) / z_range * (rows - 1)
    normalized_yz = np.column_stack((normalized_cols, normalized_rows))
    pixel_rows, pixel_cols = np.indices((rows, cols))
    pixel_coordinates = np.column_stack((pixel_cols.reshape(-1), pixel_rows.reshape(-1))).astype(
        float
    )
    distance_matrix = np.linalg.norm(
        normalized_yz[:, None, :] - pixel_coordinates[None, :, :], axis=2
    )
    marker_indices, pixel_flat_indices = linear_sum_assignment(distance_matrix)
    marker_pixel_rows = np.full(marker_count, -1, dtype=int)
    marker_pixel_cols = np.full(marker_count, -1, dtype=int)

    for marker_index, pixel_flat_index in zip(marker_indices, pixel_flat_indices):
        row = int(pixel_flat_index // cols)
        col = int(pixel_flat_index % cols)
        marker_pixel_rows[marker_index] = row
        marker_pixel_cols[marker_index] = col

    if np.any(marker_pixel_rows < 0):
        raise RuntimeError("Some markers could not be mapped to pixels.")

    print("\n7×7 marker-to-pixel mapping")
    print("-" * 70)

    for marker_index in range(marker_count):
        print(
            f"config marker {marker_index:02d}"
            f" -> pixel "
            f"(row={marker_pixel_rows[marker_index]}, "
            f"col={marker_pixel_cols[marker_index]})"
        )

    return (marker_pixel_rows, marker_pixel_cols, normalized_yz)


def interpolate_curvature_to_pixel_grid(
    marker_values, marker_pixel_rows, marker_pixel_cols, rows=7, cols=7
):
    marker_values = np.asarray(marker_values, dtype=float).reshape(-1)
    marker_pixel_rows = np.asarray(marker_pixel_rows, dtype=int).reshape(-1)
    marker_pixel_cols = np.asarray(marker_pixel_cols, dtype=int).reshape(-1)

    if not (len(marker_values) == len(marker_pixel_rows) == len(marker_pixel_cols)):
        raise ValueError("marker_values length does not match the pixel mapping.")

    valid_mask = np.isfinite(marker_values)

    if not np.any(valid_mask):
        return np.full((rows, cols), np.nan, dtype=float)

    known_points = np.column_stack(
        (marker_pixel_cols[valid_mask], marker_pixel_rows[valid_mask])
    ).astype(float)
    known_values = marker_values[valid_mask]
    grid_rows, grid_cols = np.indices((rows, cols))
    query_points = np.column_stack((grid_cols.reshape(-1), grid_rows.reshape(-1))).astype(float)

    if CURVATURE_INTERPOLATION_METHOD == "linear" and len(known_points) >= 3:
        try:
            interpolated_flat = griddata(known_points, known_values, query_points, method="linear")
        except Exception as error:
            print(
                "Warning: linear interpolation failed; "
                "falling back to nearest-neighbor interpolation for all values."
            )
            print(f"Cause: {error}")

            interpolated_flat = np.full(len(query_points), np.nan, dtype=float)
    else:
        interpolated_flat = np.full(len(query_points), np.nan, dtype=float)

    nearest_flat = griddata(known_points, known_values, query_points, method="nearest")
    missing_mask = ~np.isfinite(interpolated_flat)
    interpolated_flat[missing_mask] = nearest_flat[missing_mask]
    pixel_grid = interpolated_flat.reshape(rows, cols)

    for marker_index in range(len(marker_values)):
        value = marker_values[marker_index]

        if not np.isfinite(value):
            continue

        row = marker_pixel_rows[marker_index]
        col = marker_pixel_cols[marker_index]
        pixel_grid[row, col] = value

    return pixel_grid


def compute_all_pixel_curvature_grids(
    curvature_array, marker_pixel_rows, marker_pixel_cols, rows=7, cols=7
):
    curvature_array = np.asarray(curvature_array, dtype=float)
    frame_count = curvature_array.shape[0]

    pixel_grids = np.full((frame_count, rows, cols), np.nan, dtype=float)

    for frame_index in range(frame_count):
        pixel_grids[frame_index] = interpolate_curvature_to_pixel_grid(
            marker_values=curvature_array[frame_index],
            marker_pixel_rows=marker_pixel_rows,
            marker_pixel_cols=marker_pixel_cols,
            rows=rows,
            cols=cols,
        )

    return pixel_grids


def calculate_curvature_color_range(arrays):
    if isinstance(arrays, np.ndarray):
        arrays = [arrays]

    valid_parts = []

    for array in arrays:
        array = np.asarray(array, dtype=float)
        values = array[np.isfinite(array)]

        if values.size > 0:
            valid_parts.append(values)

    if not valid_parts:
        return -1.0, 1.0

    all_values = np.concatenate(valid_parts)

    if CURVATURE_CENTER_ZERO:
        limit = float(np.percentile(np.abs(all_values), CURVATURE_COLOR_PERCENTILE))

        if limit < EPS:
            limit = float(np.max(np.abs(all_values)))

        if limit < EPS:
            limit = 1.0

        return -limit, limit

    lower = 100.0 - CURVATURE_COLOR_PERCENTILE
    vmin = float(np.percentile(all_values, lower))
    vmax = float(np.percentile(all_values, CURVATURE_COLOR_PERCENTILE))

    if abs(vmax - vmin) < EPS:
        vmax = vmin + 1.0

    return vmin, vmax


def create_curvature_normalization(vmin, vmax):
    if CURVATURE_CENTER_ZERO and vmin < 0 < vmax:
        return TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

    return Normalize(vmin=vmin, vmax=vmax)


def create_7x7_curvature_heatmap_animation(
    curvature_array,
    config_positions,
    output_file,
    title,
    fps=15,
    max_frames=300,
    vmin=None,
    vmax=None,
):
    curvature_array = np.asarray(curvature_array, dtype=float)
    output_file = Path(output_file)

    if curvature_array.ndim != 2:
        raise ValueError("curvature_array must be a (frames, markers) array.")

    frame_count = curvature_array.shape[0]
    marker_count = curvature_array.shape[1]

    (marker_pixel_rows, marker_pixel_cols, _) = create_marker_to_pixel_mapping(
        config_positions=config_positions, rows=CURVATURE_GRID_ROWS, cols=CURVATURE_GRID_COLS
    )

    if len(marker_pixel_rows) != marker_count:
        raise ValueError("The curvature marker count does not match the configured marker count.")

    pixel_grids = compute_all_pixel_curvature_grids(
        curvature_array=curvature_array,
        marker_pixel_rows=marker_pixel_rows,
        marker_pixel_cols=marker_pixel_cols,
        rows=CURVATURE_GRID_ROWS,
        cols=CURVATURE_GRID_COLS,
    )
    frame_indices = calculate_animation_frame_indices(frame_count, max_frames)
    selected_pixel_grids = pixel_grids[frame_indices]

    if vmin is None or vmax is None:
        vmin, vmax = calculate_curvature_color_range(selected_pixel_grids)

    normalization = create_curvature_normalization(vmin, vmax)

    marker_lookup = np.full((CURVATURE_GRID_ROWS, CURVATURE_GRID_COLS), -1, dtype=int)

    for marker_index in range(marker_count):
        marker_lookup[marker_pixel_rows[marker_index], marker_pixel_cols[marker_index]] = (
            marker_index
        )

    figure, axis = plt.subplots(figsize=(8, 8))
    first_grid = selected_pixel_grids[0]
    image = axis.imshow(
        first_grid, cmap="coolwarm", norm=normalization, interpolation="nearest", origin="upper"
    )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    colorbar.set_label("Gaussian curvature / angle defect (rad)")

    axis.set_xticks(np.arange(CURVATURE_GRID_COLS))

    axis.set_yticks(np.arange(CURVATURE_GRID_ROWS))

    axis.set_xlabel("Pixel column (relative Y direction)")

    axis.set_ylabel("Pixel row (relative Z direction)")

    axis.set_xticks(np.arange(-0.5, CURVATURE_GRID_COLS, 1), minor=True)

    axis.set_yticks(np.arange(-0.5, CURVATURE_GRID_ROWS, 1), minor=True)

    axis.grid(which="minor", linewidth=1.0)

    axis.tick_params(which="minor", bottom=False, left=False)

    pixel_texts = []

    for row in range(CURVATURE_GRID_ROWS):
        row_texts = []

        for col in range(CURVATURE_GRID_COLS):
            text = axis.text(col, row, "", ha="center", va="center", fontsize=7)

            row_texts.append(text)

        pixel_texts.append(row_texts)

    def update(animation_frame_index):
        original_frame_index = int(frame_indices[animation_frame_index])
        current_grid = pixel_grids[original_frame_index]
        current_marker_values = curvature_array[original_frame_index]

        image.set_data(current_grid)

        axis.set_title(f"{title}\nFrame {original_frame_index} / {frame_count - 1}")

        for row in range(CURVATURE_GRID_ROWS):
            for col in range(CURVATURE_GRID_COLS):
                value = current_grid[row, col]
                marker_index = marker_lookup[row, col]
                lines = []

                if marker_index >= 0 and CURVATURE_SHOW_MARKER_INDEX:
                    lines.append(f"M{marker_index:02d}")

                if CURVATURE_SHOW_PIXEL_VALUES:
                    if np.isfinite(value):
                        lines.append(format(float(value), CURVATURE_VALUE_FORMAT))
                    else:
                        lines.append("NaN")

                text_object = pixel_texts[row][col]

                text_object.set_text("\n".join(lines))

                normalized_value = normalization(value) if np.isfinite(value) else 0.5

                if normalized_value < 0.23 or normalized_value > 0.77:
                    text_object.set_color("white")
                else:
                    text_object.set_color("black")

                if marker_index >= 0:
                    text_object.set_fontweight("bold")
                else:
                    text_object.set_fontweight("normal")

        finite_values = current_marker_values[np.isfinite(current_marker_values)]

        if finite_values.size > 0:
            axis.set_xlabel(
                "Pixel column (relative Y direction)\n"
                f"Marker min={np.min(finite_values):.5f}, "
                f"max={np.max(finite_values):.5f}, "
                f"mean={np.mean(finite_values):.5f}"
            )

        return [image]

    animation = FuncAnimation(
        figure,
        update,
        frames=len(frame_indices),
        interval=1000.0 / fps,
        blit=False,
        repeat=True,
        cache_frame_data=False,
    )

    writer = PillowWriter(fps=fps)

    print("\nGenerating 7×7 Gaussian-curvature heatmap animation")
    print("-" * 70)
    print(f"Name: {title}")
    print(f"Original Frame count: {frame_count}")
    print(f"Output animation Frame count: {len(frame_indices)}")
    print(f"Color scale range: [{vmin:.8f}, {vmax:.8f}]")
    print(f"Output path: {output_file}")

    animation.save(output_file, writer=writer, dpi=CURVATURE_HEATMAP_DPI)

    plt.close(figure)

    print(f"Heatmap animation generated: {output_file}")

    return {
        "pixel_grids": pixel_grids,
        "marker_pixel_rows": marker_pixel_rows,
        "marker_pixel_cols": marker_pixel_cols,
        "vmin": vmin,
        "vmax": vmax,
    }


def save_marker_pixel_mapping_csv(file_path, marker_pixel_rows, marker_pixel_cols):
    rows = []

    for marker_index in range(len(marker_pixel_rows)):
        rows.append(
            {
                "config_marker_index": marker_index,
                "pixel_row": int(marker_pixel_rows[marker_index]),
                "pixel_col": int(marker_pixel_cols[marker_index]),
            }
        )

    outputs.save_csv(file_path, rows)


# Evaluation for one simulator
def evaluate_simulator(
    sim_file, label, real_mean_curvature, vertex_type, config_data
):
    print("\n")
    print("=" * 70)
    print(label.upper())
    print("=" * 70)

    sim_data = load_json(sim_file)
    (sim_raw_positions, sim_marker_names) = load_sim_markers(sim_data)

    sim_bound_positions, *_ = bind_markers_to_config(
        positions=sim_raw_positions,
        marker_names=sim_marker_names,
        config_positions=config_data["translations"],
        label=label,
    )

    if GENERATE_3D_ANIMATION:
        create_3d_marker_animation(
            positions=sim_bound_positions,
            faces=config_data["faces"],
            output_file=(OUTPUT_DIR / (f"{label.lower()}_3d_marker_animation.gif")),
            title=f"{label} 3D Marker Array",
            fps=ANIMATION_FPS,
            max_frames=ANIMATION_MAX_FRAMES,
            draw_faces=ANIMATION_DRAW_FACES,
        )

    print(f"Computing Gaussian curvature for {label}...")

    sim_curvature_full = compute_all_curvatures(
        positions=sim_bound_positions, faces=config_data["faces"], vertex_type=vertex_type
    )
    (real_curvature, sim_curvature) = align_curvature_frame_count(
        real_mean_curvature, sim_curvature_full
    )
    metrics = compute_error_metrics(
        real_curvature=real_curvature,
        sim_curvature=sim_curvature,
        corner=config_data["corner"],
        edge=config_data["edge"],
        inner=config_data["inner"],
    )

    if COMPUTE_DTW_METRICS:
        print(f"Computing {label} DTW...")

        metrics["dtw"] = compute_dtw_metrics(
            real_curvature=real_curvature,
            sim_curvature=sim_curvature,
            corner=config_data["corner"],
            edge=config_data["edge"],
            inner=config_data["inner"],
        )

    print(f"\n{label} curvature error (C-1 vector-norm method)")
    print("-" * 70)
    print(f"RMSE: {metrics['rmse_vector_norm']:.10f}")
    print(f"Mean vector norm: {metrics['mean_vector_norm']:.10f}")

    frame_norm_std = (
        float(safe_nanstd(metrics["frame_vector_norm"]))
        if len(metrics["frame_vector_norm"]) > 1
        else 0.0
    )

    print(f"Standard deviation of per-frame norms: {frame_norm_std:.10f}")

    for group_name, group_result in metrics["group_metrics"].items():
        print(f"{group_name} RMSE: {group_result['rmse_vector_norm']:.10f}")

    if COMPUTE_DTW_METRICS:
        dtw = metrics["dtw"]

        print(f"\n{label} DTW metrics (C-1 method)")
        print("-" * 70)
        print(f"DTW: {dtw['dtw_mean_vector_norm']:.10f}")
        print(f"DTW-RMSE: {dtw['dtw_rmse_vector_norm']:.10f}")
        print(f"Cumulative DTW distance: {dtw['dtw_distance']:.10f}")
        print(f"Path length: {dtw['path_length']}")
        print(f"Mean temporal warping amount: {dtw['dtw_warp_amount']:.4f} frames")
        print(
            "Mean temporal offset: "
            f"{dtw['dtw_mean_time_shift']:+.4f} frames"
            "(positive values indicate that the simulation lags behind the reference )"
        )

        reduction = metrics["rmse_vector_norm"] - dtw["dtw_rmse_vector_norm"]

        if metrics["rmse_vector_norm"] > 0:
            reduction_ratio = reduction / metrics["rmse_vector_norm"] * 100.0
        else:
            reduction_ratio = 0.0

        print(f"RMSE reduction after time alignment: {reduction:.10f}({reduction_ratio:.2f}% )")

        for group_name, group_result in dtw["group_dtw"].items():
            print(f"{group_name} DTW: {group_result['dtw_mean_vector_norm']:.10f}")

    if GENERATE_CURVATURE_HEATMAP_ANIMATION:
        (shared_vmin, shared_vmax) = calculate_curvature_color_range(
            [real_curvature, sim_curvature]
        )

        real_heatmap_result = create_7x7_curvature_heatmap_animation(
            curvature_array=real_curvature,
            config_positions=config_data["translations"],
            output_file=(OUTPUT_DIR / (f"{label.lower()}_real_curvature_7x7.gif")),
            title=f"Ground Truth Gaussian Curvature (aligned with {label})",
            fps=CURVATURE_HEATMAP_FPS,
            max_frames=CURVATURE_HEATMAP_MAX_FRAMES,
            vmin=shared_vmin,
            vmax=shared_vmax,
        )

        sim_heatmap_result = create_7x7_curvature_heatmap_animation(
            curvature_array=sim_curvature,
            config_positions=config_data["translations"],
            output_file=(OUTPUT_DIR / (f"{label.lower()}_sim_curvature_7x7.gif")),
            title=f"{label} Gaussian Curvature",
            fps=CURVATURE_HEATMAP_FPS,
            max_frames=CURVATURE_HEATMAP_MAX_FRAMES,
            vmin=shared_vmin,
            vmax=shared_vmax,
        )

        difference_vmin, difference_vmax = calculate_curvature_color_range(metrics["difference"])

        difference_heatmap_result = create_7x7_curvature_heatmap_animation(
            curvature_array=metrics["difference"],
            config_positions=config_data["translations"],
            output_file=(OUTPUT_DIR / (f"{label.lower()}_curvature_difference_7x7.gif")),
            title=f"{label} - Ground Truth Gaussian Curvature Difference",
            fps=CURVATURE_HEATMAP_FPS,
            max_frames=CURVATURE_HEATMAP_MAX_FRAMES,
            vmin=difference_vmin,
            vmax=difference_vmax,
        )

        if outputs.SAVE_INTERMEDIATE_DATA:
            np.save(
                OUTPUT_DIR / (f"{label.lower()}_real_curvature_7x7.npy"),
                real_heatmap_result["pixel_grids"],
            )

            np.save(
                OUTPUT_DIR / (f"{label.lower()}_sim_curvature_7x7.npy"),
                sim_heatmap_result["pixel_grids"],
            )

            np.save(
                OUTPUT_DIR / (f"{label.lower()}_curvature_difference_7x7.npy"),
                difference_heatmap_result["pixel_grids"],
            )

            save_marker_pixel_mapping_csv(
                OUTPUT_DIR / "marker_to_7x7_pixel_mapping.csv",
                real_heatmap_result["marker_pixel_rows"],
                real_heatmap_result["marker_pixel_cols"],
            )

    metrics["_aligned_sim_trajectory"] = sim_curvature

    if outputs.SAVE_DTW_DETAILS and "dtw" in metrics:
        outputs.save_dtw_details(OUTPUT_DIR, label, metrics)

    return metrics


# Evaluation entry point
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("C-11 Textile Gaussian Curvature Analysis")
    print("=" * 70)
    print(
        "Error metric: C-1 vector norm\n"
        "  RMSE = sqrt(mean_f(||d_f||^2))\n"
        "  DTW = sum_k(||d_k||) / path length\n"
        "  where d is the per-frame 25-marker curvature-difference vector"
    )

    # Load the geometry and measured trajectories.
    config_raw = load_json(CONFIG_FILE)
    config_data = load_config(config_raw)

    vertex_type = create_vertex_type_array(
        marker_count=(config_data["translations"].shape[0]),
        corner=config_data["corner"],
        edge=config_data["edge"],
        inner=config_data["inner"],
    )

    real_bundle = load_all_real_curvature_trajectories(
        config_data=config_data, vertex_type=vertex_type
    )

    if outputs.SAVE_MARKER_BINDING:
        outputs.save_csv(OUTPUT_DIR / "real_marker_binding.csv", real_bundle["binding_rows"])

    real_curvature_stack = align_curvature_trajectories(
        real_bundle["curvatures"], real_bundle["names"]
    )
    mean_result = compute_mean_real_curvature(real_curvature_stack)
    real_mean_curvature = mean_result["mean"]

    real_baseline = evaluate_real_trajectories(
        stacked=real_curvature_stack,
        names=real_bundle["names"],
        mean_curvature=real_mean_curvature,
        config_data=config_data,
    )

    if GENERATE_3D_ANIMATION:
        print(f"\nReference real trajectory for 3D animation: {real_bundle['reference_name']}")

        create_3d_marker_animation(
            positions=real_bundle["reference_positions"],
            faces=config_data["faces"],
            output_file=(OUTPUT_DIR / "real_3d_marker_animation.gif"),
            title=f"Ground Truth 3D Marker Array ({real_bundle['reference_name']})",
            fps=ANIMATION_FPS,
            max_frames=ANIMATION_MAX_FRAMES,
            draw_faces=ANIMATION_DRAW_FACES,
        )

    results = []

    # Evaluate each active simulator.
    for label in ACTIVE_SIMULATORS:
        sim_file = get_simulation_file(label)
        if not sim_file.exists():
            print(f"\nWarning: {label} file does not exist; skipped.\n{sim_file}")
            continue

        metrics = evaluate_simulator(
            sim_file=sim_file,
            label=label,
            real_mean_curvature=real_mean_curvature,
            vertex_type=vertex_type,
            config_data=config_data,
        )

        results.append((label, metrics))

    if not results:
        raise FileNotFoundError("No simulation files are available for the active simulators.")

    # Summarize results and generate plots.
    outputs.report_deformation(OUTPUT_DIR, results, real_baseline, "marker")
    if outputs.SAVE_INTERMEDIATE_DATA:
        outputs.save_intermediate(
            OUTPUT_DIR, results, real_baseline, real_curvature_stack, mean_result, "curvature", "marker"
        )

    baseline_for_plot = real_baseline if PLOT_REAL_BASELINE else None

    if PLOT_RESULTS:
        plot_frame_error_comparison(results, real_baseline=baseline_for_plot)

        plot_marker_error_comparison(results, real_baseline=baseline_for_plot)

        plot_group_error_comparison(results, real_baseline=baseline_for_plot)

        if PLOT_REAL_BASELINE:
            plot_real_baseline_rmse(real_baseline, results)

            if COMPUTE_DTW_METRICS:
                plot_real_baseline_dtw(real_baseline, results)

        if COMPUTE_DTW_METRICS:
            plot_dtw_alignment_paths(results)

    plot_mean_trajectory_comparison(
        real_trajectory_stack=real_curvature_stack,
        results=results,
        state_label="Gaussian Curvature Vector L2 Norm",
        output_filename="trajectory_comparison.png",
    )

    print("\nAnalysis complete.")
    print(f"Results saved to: {OUTPUT_DIR}")

    statistics = real_baseline["statistics"]

    print("\nComparison of real baseline and simulation errors (C-1 vector-norm method)")
    print("-" * 70)
    print(f"Number of real trajectories: {statistics['trajectory_count']}")
    print(
        f"Real RMSE mean ± standard deviation: "
        f"{statistics['rmse_vector_norm_mean']:.10f}"
        f" ± "
        f"{statistics['rmse_vector_norm_std']:.10f}"
    )

    for label, metrics in results:
        print(f"{label} RMSE: {metrics['rmse_vector_norm']:.10f}")

    if COMPUTE_DTW_METRICS:
        print(
            f"\nReal DTW mean ± standard deviation: "
            f"{statistics['dtw_mean_vector_norm_mean']:.10f}"
            f" ± "
            f"{statistics['dtw_mean_vector_norm_std']:.10f}"
        )

        for label, metrics in results:
            print(f"{label} DTW: {metrics['dtw']['dtw_mean_vector_norm']:.10f}")

    print(
        "\nIf simulation values fall within the real mean ± standard deviation range,\n"
        "their errors are close to the repeatability level of the real experiments."
    )

if __name__ == "__main__":
    main()
