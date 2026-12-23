"""Evaluate changes in triangle areas during foam bending."""

import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from scipy.optimize import linear_sum_assignment

try:
    from metrics import _outputs as outputs
except ModuleNotFoundError:  # Direct execution from the metrics directory.
    import _outputs as outputs

# Experiment settings
MATERIAL = "soft"
TASK = "default"
TRIAL = "1"
ACTIVE_SIMULATORS = ("Newton", "IsaacSim", "Genesis")

# Input paths
ROOT_DIR = outputs.PROJECT_ROOT
RESULTS_DIR = ROOT_DIR / "results"
REAL_DIR = ROOT_DIR / "data" / "deformable" / "foam bending" / "json" / MATERIAL
REAL_FILE_PATTERN = "*.json"
SIMULATOR_DIRS = {
    "Newton": RESULTS_DIR / "newton" / "foam bending" / MATERIAL / TASK,
    "IsaacSim": RESULTS_DIR / "isaacsim" / "foam bending" / MATERIAL / TASK,
    "Genesis": RESULTS_DIR / "genesis" / "foam bending" / MATERIAL / TASK,
}
CONFIG_FILE = ROOT_DIR / "metadata" / "deformable" / "foam bending.json"

# Output paths
OUTPUT_DIR = outputs.output_directory("foam bending", TRIAL, MATERIAL, TASK)

# Markers and geometry
CONFIG_LENGTH_TO_MM = 1000.0
LENGTH_UNIT_LABEL = "mm"
AREA_UNIT_LABEL = "mm^2"
EXPECTED_MARKER_COUNT = 14
PLANE_COUNT = 1
MARKERS_PER_PLANE = 14
POINTS_PER_ROW = 7
CELLS_PER_PLANE = 6
FACES_PER_CELL = 2
FACES_PER_PLANE = CELLS_PER_PLANE * FACES_PER_CELL
EXPECTED_FACE_COUNT = PLANE_COUNT * FACES_PER_PLANE


def faces_of_cells(cell_indices):
    return np.array(
        [
            cell_index * FACES_PER_CELL + offset
            for cell_index in cell_indices
            for offset in range(FACES_PER_CELL)
        ],
        dtype=int,
    )


GROUP_DEFINITIONS = {
    "near_base_1": faces_of_cells([0, 1]),
    "center": faces_of_cells([2, 3]),
    "near_base_2": faces_of_cells([4, 5]),
}
GROUP_NAMES = list(GROUP_DEFINITIONS.keys())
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
ANIMATION_DRAW_FACES = False
ANIMATION_MARGIN_RATIO = 0.10
ANIMATION_ELEVATION = 25
ANIMATION_AZIMUTH = -60
ANIMATION_SHOW_FRAME_NUMBER = False

GENERATE_AREA_HEATMAP_ANIMATION = False
GENERATE_AREA_SNAPSHOT = False
AREA_HEATMAP_FPS = 10
AREA_HEATMAP_MAX_FRAMES = 300
AREA_HEATMAP_DPI = 130
AREA_COLORMAP = "viridis"
AREA_DIFFERENCE_COLORMAP = "coolwarm"
AREA_COLOR_PERCENTILE = 99.0
AREA_SHOW_VALUES = False
AREA_TEXT_SIZE = 6
PLANE_Y_SPACING = 2.6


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

    possible_container_names = [
        "foam",
        "textile",
        "markers",
        "marker",
        "cloth",
        "fabric",
        "cuboid",
        "elastic",
        "object",
    ]

    for container_name in possible_container_names:
        if container_name in data and isinstance(data[container_name], dict):
            container = data[container_name]

            if any(str(key).startswith("marker") for key in container.keys()):
                return container

    if any(str(key).startswith("marker") for key in data.keys()):
        return data

    fallback = [
        key
        for key, value in data.items()
        if isinstance(value, dict)
        and any(str(inner).startswith("marker") for inner in value.keys())
    ]

    if len(fallback) == 1:
        print(f"Read marker data using the unique candidate field at the top level: {fallback[0]}")

        return data[fallback[0]]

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


def expected_plane_faces(marker_offset):
    faces = []

    for cell_index in range(CELLS_PER_PLANE):
        lower_left = marker_offset + cell_index
        lower_right = marker_offset + cell_index + 1
        upper_left = marker_offset + POINTS_PER_ROW + cell_index
        upper_right = marker_offset + POINTS_PER_ROW + cell_index + 1

        faces.append([lower_left, upper_left, upper_right])

        faces.append([lower_left, upper_right, lower_right])

    return np.asarray(faces, dtype=int)


def verify_and_fix_faces(raw_faces):
    if raw_faces.shape != (EXPECTED_FACE_COUNT, 3):
        raise ValueError(
            "Invalid configuration face array shape: "
            f"{raw_faces.shape} ; "
            f"expected ({EXPECTED_FACE_COUNT}, 3)."
        )

    if np.max(raw_faces) == EXPECTED_MARKER_COUNT:
        print("Detected 1-based face indices; converted to 0-based.")

        raw_faces = raw_faces - 1

    corrected_planes = []
    faces_corrected = False

    for plane_index in range(PLANE_COUNT):
        start = plane_index * FACES_PER_PLANE
        actual = raw_faces[start : start + FACES_PER_PLANE]
        expected = expected_plane_faces(plane_index * MARKERS_PER_PLANE)

        if np.array_equal(actual, expected):
            corrected_planes.append(actual)
            continue

        if plane_index > 0 and np.array_equal(actual, expected_plane_faces(0)):
            print(
                f"Detected "
                f"{FACES_PER_PLANE} cells face "
                "reuse first-plane indices;\n"
                "correcting to the expected indices for this plane: "
                f"{plane_index * MARKERS_PER_PLANE}-"
                f"{(plane_index + 1) * MARKERS_PER_PLANE - 1}."
            )

            corrected_planes.append(expected)
            faces_corrected = True
            continue

        raise ValueError(
            f"Faces for configuration plane {plane_index + 1} "
            "do not match the expected structure and cannot be corrected automatically.\n"
            f"Actual: {actual.tolist()}\n"
            f"Expected: {expected.tolist()}"
        )

    return (np.vstack(corrected_planes), faces_corrected)


def face_metadata(face_index):
    plane_index = face_index // FACES_PER_PLANE
    local_index = face_index % FACES_PER_PLANE

    return (plane_index, local_index // FACES_PER_CELL, local_index % FACES_PER_CELL)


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
    raw_faces = find_config_faces(config)
    marker_count = translations.shape[0]

    if marker_count != EXPECTED_MARKER_COUNT:
        raise ValueError(f"Incorrect number of markers in configuration: {marker_count}")

    (faces, faces_corrected) = verify_and_fix_faces(raw_faces)

    if np.max(faces) >= marker_count:
        raise ValueError("Face indices exceed the marker index range.")

    print("\nConfiguration")
    print("-" * 70)
    print(f"Marker count: {marker_count}")
    print(f"Face count: {len(faces)}")
    print(f"Plane count: {PLANE_COUNT}")
    print(f"Faces per plane: {FACES_PER_PLANE}")

    if faces_corrected:
        print("Face indices for the second plane were corrected automatically.")

    for group_name, indices in GROUP_DEFINITIONS.items():
        print(f"{group_name}: faces {int(indices[0])}-{int(indices[-1])}")

    return {
        "translations": translations,
        "faces": faces,
        "faces_corrected": faces_corrected,
        "groups": {
            name: np.asarray(indices, dtype=int) for name, indices in GROUP_DEFINITIONS.items()
        },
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

    length_factor = CONFIG_LENGTH_TO_MM / scale

    print(
        f"  {label}: coordinates × {length_factor:g} "
        f"converted to {LENGTH_UNIT_LABEL}"
        f" (area × {length_factor**2:g} "
        f"converted to {AREA_UNIT_LABEL} )"
    )

    positions = positions * length_factor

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
                "first_frame_distance_mm": distance * length_factor,
                "config_scale": float(scale),
            }
        )

    return (reordered_positions, mapping, binding_rows, scale)


# Triangle areas
def triangle_area(point_a, point_b, point_c):
    if not (
        np.all(np.isfinite(point_a))
        and np.all(np.isfinite(point_b))
        and np.all(np.isfinite(point_c))
    ):
        return np.nan

    cross_product = np.cross(point_b - point_a, point_c - point_a)

    return float(0.5 * np.linalg.norm(cross_product))


def compute_face_areas_frame(points, faces):
    areas = np.full(len(faces), np.nan, dtype=float)

    for face_index, face in enumerate(faces):
        first, second, third = map(int, face)
        areas[face_index] = triangle_area(points[first], points[second], points[third])

    return areas


def compute_all_areas(positions, faces):
    frame_count = positions.shape[0]

    areas = np.full((frame_count, len(faces)), np.nan, dtype=float)

    for frame_index in range(frame_count):
        areas[frame_index] = compute_face_areas_frame(positions[frame_index], faces)

    return areas


def areas_to_plane_grids(areas):
    areas = np.asarray(areas, dtype=float)

    return areas.reshape(areas.shape[:-1] + (PLANE_COUNT, FACES_PER_PLANE))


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


def compute_error_metrics(real_area, sim_area, groups):
    difference = sim_area - real_area
    absolute_difference = np.abs(difference)
    squared_difference = difference**2
    frame_mae = np.nanmean(absolute_difference, axis=1)
    frame_rmse = np.sqrt(np.nanmean(squared_difference, axis=1))
    frame_signed_mean = np.nanmean(difference, axis=1)
    face_mae = np.nanmean(absolute_difference, axis=0)
    face_rmse = np.sqrt(np.nanmean(squared_difference, axis=0))

    results = {
        "difference": difference,
        "absolute_difference": absolute_difference,
        "frame_mae": frame_mae,
        "frame_rmse": frame_rmse,
        "frame_signed_mean": frame_signed_mean,
        "face_mae": face_mae,
        "face_rmse": face_rmse,
        "overall_mae": float(np.nanmean(absolute_difference)),
        "overall_rmse": float(np.sqrt(np.nanmean(squared_difference))),
        "overall_signed_mean": float(np.nanmean(difference)),
    }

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


def resample_area_frames(area, target_frames):
    frame_count = area.shape[0]
    marker_count = area.shape[1]

    if frame_count == target_frames:
        return area.copy()

    source_positions = np.linspace(0.0, 1.0, frame_count)
    target_positions = np.linspace(0.0, 1.0, target_frames)

    result = np.full((target_frames, marker_count), np.nan, dtype=float)

    for marker_index in range(marker_count):
        column = area[:, marker_index]
        valid = np.isfinite(column)

        if np.count_nonzero(valid) < 2:
            continue

        result[:, marker_index] = np.interp(
            target_positions, source_positions[valid], column[valid]
        )

    return result


def align_area_trajectories(area_list, names):
    frame_counts = [area.shape[0] for area in area_list]
    marker_counts = {area.shape[1] for area in area_list}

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

        aligned = [area[:target_frames] for area in area_list]
    elif REAL_TRAJECTORY_ALIGN_MODE == "resample":
        if REAL_TRAJECTORY_RESAMPLE_FRAMES is None:
            target_frames = minimum_frames
        else:
            target_frames = int(REAL_TRAJECTORY_RESAMPLE_FRAMES)

        print(f"Alignment: linearly resample to {target_frames} frames")

        aligned = [resample_area_frames(area, target_frames) for area in area_list]
    elif REAL_TRAJECTORY_ALIGN_MODE == "dtw":
        reference_index = REAL_ANIMATION_REFERENCE_INDEX

        if not (0 <= reference_index < len(area_list)):
            reference_index = 0

        reference = area_list[reference_index]
        target_frames = reference.shape[0]

        print(
            "Alignment: DTW-warp to the reference trajectory "
            f"{names[reference_index]} time axis"
            f"({target_frames} frames )"
        )

        aligned = []

        for index, area in enumerate(area_list):
            if index == reference_index:
                aligned.append(area.copy())
                continue

            aligned.append(warp_area_to_reference(area, reference))
    else:
        raise ValueError(
            "REAL_TRAJECTORY_ALIGN_MODE must be "
            "'truncate', 'resample', or 'dtw'; "
            f"got: {REAL_TRAJECTORY_ALIGN_MODE}"
        )

    stacked = np.stack(aligned, axis=0)

    print(f"Stacked result: {stacked.shape} (trajectories, frames, markers)")

    return stacked


def align_area_frame_count(real_area, sim_area):
    real_frame_count = real_area.shape[0]
    sim_frame_count = sim_area.shape[0]
    common_frame_count = min(real_frame_count, sim_frame_count)

    if real_frame_count != sim_frame_count:
        print("\nWarning: mean real and simulation frame counts differ")
        print("-" * 70)
        print(f"Mean real Frame count: {real_frame_count}")
        print(f"simulation Frame count: {sim_frame_count}")
        print(f"Using the first {common_frame_count} frames for comparison")

    return (real_area[:common_frame_count], sim_area[:common_frame_count])


def load_all_real_area_trajectories(config_data):
    real_files = find_real_json_files()
    names = []
    areas = []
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

        area = compute_all_areas(positions=bound_positions, faces=config_data["faces"])

        names.append(file_path.stem)
        areas.append(area)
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
        "areas": areas,
        "positions_list": positions_list,
        "binding_rows": binding_rows_list,
        "reference_index": reference_index,
        "reference_name": names[reference_index],
        "reference_positions": positions_list[reference_index],
    }


def compute_mean_real_area(stacked):
    mean_area = safe_nanmean(stacked, axis=0)
    std_area = safe_nanstd(stacked, axis=0)
    valid_count = np.sum(np.isfinite(stacked), axis=0)
    empty_cells = int(np.count_nonzero(valid_count == 0))

    print("\nMean real area trajectory")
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

    print(f"Mean area standard deviation across trajectories: {float(safe_nanmean(std_area)):.10f}")

    return {"mean": mean_area, "std": std_area, "valid_count": valid_count}


def compute_leave_one_out_mean(stacked, exclude_index):
    if stacked.shape[0] <= 1:
        return safe_nanmean(stacked, axis=0)

    kept = np.delete(stacked, exclude_index, axis=0)

    return safe_nanmean(kept, axis=0)


def evaluate_real_trajectories(stacked, names, mean_area, config_data):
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
            real_area=mean_area, sim_area=stacked[index], groups=config_data["groups"]
        )

        leave_one_out_metrics = compute_error_metrics(
            real_area=leave_one_out_mean, sim_area=stacked[index], groups=config_data["groups"]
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
                real_area=mean_area, sim_area=stacked[index], groups=config_data["groups"]
            )

            leave_one_out_dtw = compute_dtw_metrics(
                real_area=leave_one_out_mean,
                sim_area=(stacked[index]),
                groups=config_data["groups"],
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

    for group_name in GROUP_NAMES:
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

    face_rmse_stack = np.stack([metrics["face_rmse"] for metrics in selected_metrics_list], axis=0)

    baseline = {
        "rows": rows,
        "statistics": statistics,
        "metrics_list": selected_metrics_list,
        "frame_vector_norm_mean": safe_nanmean(frame_norm_stack, axis=0),
        "frame_vector_norm_std": safe_nanstd(frame_norm_stack, axis=0),
        "face_rmse_mean": safe_nanmean(face_rmse_stack, axis=0),
        "face_rmse_std": safe_nanstd(face_rmse_stack, axis=0),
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
def compute_dtw_local_cost(sim_area, real_area, columns=None):
    if columns is not None:
        columns = np.asarray(columns, dtype=int)
        sim_area = sim_area[:, columns]
        real_area = real_area[:, columns]

    sim_frames = sim_area.shape[0]
    real_frames = real_area.shape[0]

    if max(sim_frames, real_frames) > DTW_FRAME_WARNING:
        print(
            f"Note: DTW matrix size is "
            f"{sim_frames}×{real_frames} ; "
            "computation may be slow.\n"
            "Set DTW_BAND_RATIO to reduce computation time."
        )

    cost = np.empty((sim_frames, real_frames), dtype=float)
    marker_count = sim_area.shape[1]

    for frame_index in range(sim_frames):
        difference = sim_area[frame_index][None, :] - real_area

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


def evaluate_dtw_along_path(real_area, sim_area, path, groups):
    sim_indices = path[:, 0]
    real_indices = path[:, 1]
    aligned_difference = sim_area[sim_indices] - real_area[real_indices]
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
        "face_dtw_mae": safe_nanmean(np.abs(aligned_difference), axis=0),
        "face_dtw_rmse": np.sqrt(safe_nanmean(squared, axis=0)),
    }

    sim_frames = sim_area.shape[0]
    real_frames = real_area.shape[0]
    slope = sim_frames / real_frames if real_frames > 0 else 1.0
    diagonal_reference = real_indices.astype(float) * slope
    time_shift = sim_indices.astype(float) - diagonal_reference
    results["dtw_mean_time_shift"] = float(np.mean(time_shift))
    results["dtw_max_time_shift"] = float(np.max(np.abs(time_shift)))
    results["dtw_warp_amount"] = float(np.mean(np.abs(time_shift)))
    group_dtw = {}

    for group_name, indices in groups.items():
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


def compute_independent_marker_dtw(real_area, sim_area):
    marker_count = real_area.shape[1]
    distances = np.full(marker_count, np.nan, dtype=float)
    shifts = np.full(marker_count, np.nan, dtype=float)

    for marker_index in range(marker_count):
        columns = np.array([marker_index], dtype=int)
        cost, _ = compute_dtw_local_cost(sim_area, real_area, columns=columns)

        try:
            path, total_cost = compute_dtw_path(cost, DTW_BAND_RATIO)
        except ValueError:
            continue

        distances[marker_index] = total_cost / path.shape[0]
        slope = sim_area.shape[0] / real_area.shape[0]
        shifts[marker_index] = float(np.mean(path[:, 0] - path[:, 1] * slope))

    return {"independent_dtw_normalized": distances, "independent_dtw_time_shift": shifts}


def compute_dtw_metrics(real_area, sim_area, groups):
    cost, invalid_count = compute_dtw_local_cost(sim_area, real_area)
    path, total_cost = compute_dtw_path(cost, DTW_BAND_RATIO)
    results = evaluate_dtw_along_path(
        real_area=real_area, sim_area=sim_area, path=path, groups=groups
    )
    results["dtw_distance"] = float(total_cost)
    results["dtw_normalized_distance"] = float(total_cost / max(path.shape[0], 1))
    results["dtw_local_cost_mode"] = DTW_LOCAL_COST
    results["dtw_band_ratio"] = DTW_BAND_RATIO
    results["dtw_invalid_cost_cells"] = invalid_count

    if DTW_PER_MARKER_INDEPENDENT:
        results.update(compute_independent_marker_dtw(real_area, sim_area))

    return results


def warp_area_to_reference(area, reference):
    cost, _ = compute_dtw_local_cost(area, reference)
    path, _ = compute_dtw_path(cost, DTW_BAND_RATIO)
    frame_count = reference.shape[0]
    marker_count = area.shape[1]
    accumulator = np.zeros((frame_count, marker_count), dtype=float)
    counts = np.zeros((frame_count, marker_count), dtype=float)

    for source_index, reference_index in path:
        values = area[source_index]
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
    plt.ylabel("A", fontweight="bold")
    plt.title("foam bending\n(A-t)", fontweight="bold")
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
    plt.ylabel(f"Area Difference Vector Norm ({AREA_UNIT_LABEL})")
    plt.title("Per-Frame Triangle Area Error")
    plt.grid(True, alpha=0.3)
    plt.legend()

    finalize_static_plot(OUTPUT_DIR / "face_area_frame_error.png")


def plot_face_error_comparison(results, real_baseline=None):
    face_count = len(results[0][1]["face_rmse"])
    face_indices = np.arange(face_count)
    series = [(label, metrics["face_rmse"], None) for label, metrics in results]

    if real_baseline is not None:
        series.append(
            (
                "Real trajectories (mean±std)",
                real_baseline["face_rmse_mean"],
                real_baseline["face_rmse_std"],
            )
        )

    count = len(series)
    width = 0.8 / count

    plt.figure(figsize=(14, 6))

    for index, (label, values, errors) in enumerate(series):
        offset = (index - (count - 1) / 2.0) * width
        is_baseline = errors is not None

        plt.bar(
            face_indices + offset,
            values,
            width=width,
            yerr=errors,
            capsize=2 if is_baseline else 0,
            color=("gray" if is_baseline else SIMULATOR_COLORS[label]),
            label=label,
        )

    plt.xlabel("Configuration Face Index")
    plt.ylabel(f"Triangle Face Area RMSE ({AREA_UNIT_LABEL})")
    plt.title("Face-wise Triangle Area Error")
    plt.xticks(face_indices)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()

    finalize_static_plot(OUTPUT_DIR / "face_area_face_rmse.png")


def plot_group_error_comparison(results, real_baseline=None):
    group_names = GROUP_NAMES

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
    plt.xlabel("Plane")
    plt.ylabel(f"Triangle Face Area RMSE ({AREA_UNIT_LABEL})")
    plt.title("Triangle Area Error by Plane")
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend()

    finalize_static_plot(OUTPUT_DIR / "face_area_group_rmse.png")


def plot_real_baseline_rmse(real_baseline, results=None):
    plot_baseline_metric(
        real_baseline=real_baseline,
        results=results,
        row_key="rmse",
        statistic_key="rmse_vector_norm",
        metric_reader=(lambda metrics: metrics["rmse_vector_norm"]),
        y_label=f"Triangle Face Area RMSE ({AREA_UNIT_LABEL})",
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
        y_label="Triangle Area DTW",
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


# Triangle area maps
def build_plane_triangle_polygons(faces, plane_index):
    faces = np.asarray(faces, dtype=int)
    start_face = plane_index * FACES_PER_PLANE
    plane_faces = faces[start_face : start_face + FACES_PER_PLANE]
    marker_offset = plane_index * MARKERS_PER_PLANE
    polygons = []
    centers = []

    for face in plane_faces:
        polygon = []

        for global_index in map(int, face):
            local_index = global_index - marker_offset

            if not (0 <= local_index < MARKERS_PER_PLANE):
                raise ValueError(
                    f"Faces on plane {plane_index + 1} "
                    f"{face.tolist()} contain indices that do not belong to that plane: "
                    f"marker {global_index}."
                )

            polygon.append(
                (float(local_index % POINTS_PER_ROW), float(local_index // POINTS_PER_ROW))
            )

        polygons.append(polygon)

        centers.append(tuple(np.mean(np.asarray(polygon, dtype=float), axis=0)))

    return polygons, centers


def calculate_area_color_range(area_arrays):
    pooled = np.concatenate([np.asarray(array, dtype=float).reshape(-1) for array in area_arrays])

    pooled = pooled[np.isfinite(pooled)]

    if pooled.size == 0:
        return 0.0, 1.0

    lower = float(np.nanpercentile(pooled, 100.0 - AREA_COLOR_PERCENTILE))
    upper = float(np.nanpercentile(pooled, AREA_COLOR_PERCENTILE))

    if upper - lower < EPS:
        upper = lower + 1.0

    return lower, upper


def apply_plane_axes(axis):
    axis.set_yticks([0.5 + plane_index * PLANE_Y_SPACING for plane_index in range(PLANE_COUNT)])

    axis.set_yticklabels([f"Plane {plane_index + 1}" for plane_index in range(PLANE_COUNT)])

    axis.set_xticks(np.arange(POINTS_PER_ROW))

    axis.set_xlabel("Column index")

    axis.set_xlim(-0.4, POINTS_PER_ROW - 0.6)

    axis.set_ylim(-0.4, (PLANE_COUNT - 1) * PLANE_Y_SPACING + 1.4)


def draw_plane_faces(
    axis, polygons_per_plane, centers_per_plane, values, normalizer, colormap, show_values
):
    patches = []

    for plane_index, polygons in enumerate(polygons_per_plane):
        y_offset = plane_index * PLANE_Y_SPACING

        for local_index, polygon in enumerate(polygons):
            face_index = plane_index * FACES_PER_PLANE + local_index
            shifted = [(point[0], point[1] + y_offset) for point in polygon]
            value = values[face_index]

            patch = axis.fill(
                [p[0] for p in shifted],
                [p[1] for p in shifted],
                facecolor=("lightgray" if not np.isfinite(value) else colormap(normalizer(value))),
                edgecolor="white",
                linewidth=0.8,
            )[0]

            patches.append(patch)

            if show_values and np.isfinite(value):
                center = centers_per_plane[plane_index][local_index]

                axis.text(
                    center[0],
                    center[1] + y_offset,
                    f"{value:.3g}",
                    ha="center",
                    va="center",
                    fontsize=AREA_TEXT_SIZE,
                    color="black",
                )

    return patches


def create_plane_area_animation(
    areas, faces, output_file, title, vmin, vmax, fps, max_frames, colormap_name=None
):
    frame_indices = calculate_animation_frame_indices(areas.shape[0], max_frames)
    polygons_per_plane = []
    centers_per_plane = []

    for plane_index in range(PLANE_COUNT):
        (polygons, centers) = build_plane_triangle_polygons(faces, plane_index)

        polygons_per_plane.append(polygons)
        centers_per_plane.append(centers)

    colormap = plt.get_cmap(colormap_name or AREA_COLORMAP)
    normalizer = Normalize(vmin=vmin, vmax=vmax)
    figure, axis = plt.subplots(figsize=(9.5, 2.6 + 2.6 * PLANE_COUNT))

    figure.colorbar(
        plt.cm.ScalarMappable(norm=normalizer, cmap=colormap),
        ax=axis,
        label=f"Triangle area ({AREA_UNIT_LABEL})",
        shrink=0.85,
    )

    def render(frame_index):
        axis.clear()

        draw_plane_faces(
            axis=axis,
            polygons_per_plane=polygons_per_plane,
            centers_per_plane=centers_per_plane,
            values=areas[frame_index],
            normalizer=normalizer,
            colormap=colormap,
            show_values=AREA_SHOW_VALUES,
        )

        apply_plane_axes(axis)

        axis.set_aspect("equal", adjustable="box")

        axis.set_title(f"{title}    frame {frame_index}")

    render(frame_indices[0])

    def update(animation_index):
        render(frame_indices[animation_index])

        return []

    animation = FuncAnimation(figure, update, frames=len(frame_indices), blit=False)

    animation.save(output_file, writer=PillowWriter(fps=fps), dpi=AREA_HEATMAP_DPI)

    plt.close(figure)

    print(f"Animation saved: {output_file}")


def plot_plane_area_snapshot(values, faces, output_file, title, vmin, vmax, colormap_name=None):
    polygons_per_plane = []
    centers_per_plane = []

    for plane_index in range(PLANE_COUNT):
        (polygons, centers) = build_plane_triangle_polygons(faces, plane_index)

        polygons_per_plane.append(polygons)
        centers_per_plane.append(centers)

    colormap = plt.get_cmap(colormap_name or AREA_COLORMAP)
    normalizer = Normalize(vmin=vmin, vmax=vmax)
    figure, axis = plt.subplots(figsize=(9.5, 2.6 + 2.6 * PLANE_COUNT))

    draw_plane_faces(
        axis=axis,
        polygons_per_plane=polygons_per_plane,
        centers_per_plane=centers_per_plane,
        values=values,
        normalizer=normalizer,
        colormap=colormap,
        show_values=True,
    )

    apply_plane_axes(axis)

    axis.set_aspect("equal", adjustable="box")

    axis.set_title(title)

    figure.colorbar(
        plt.cm.ScalarMappable(norm=normalizer, cmap=colormap),
        ax=axis,
        label=f"Triangle area ({AREA_UNIT_LABEL})",
        shrink=0.85,
    )

    figure.tight_layout()

    figure.savefig(output_file, dpi=ANIMATION_DPI, bbox_inches="tight")

    if SHOW_PLOTS:
        plt.show()

    plt.close(figure)

    print(f"Image saved: {output_file}")


def save_face_definition_csv(file_path, faces):
    rows = []

    for face_index, face in enumerate(faces):
        (plane_index, cell_index, triangle_in_cell) = face_metadata(face_index)

        rows.append(
            {
                "face_index": face_index,
                "plane": plane_index + 1,
                "cell": cell_index,
                "triangle_in_cell": triangle_in_cell,
                "marker_a": int(face[0]),
                "marker_b": int(face[1]),
                "marker_c": int(face[2]),
            }
        )

    outputs.save_csv(file_path, rows)


# Evaluation for one simulator
def evaluate_simulator(sim_file, label, real_mean_area, config_data):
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

    print(f"Computing triangle areas for {label}...")

    sim_area_full = compute_all_areas(positions=sim_bound_positions, faces=config_data["faces"])
    (real_area, sim_area) = align_area_frame_count(real_mean_area, sim_area_full)
    metrics = compute_error_metrics(
        real_area=real_area, sim_area=sim_area, groups=config_data["groups"]
    )
    metrics["_aligned_sim_trajectory"] = sim_area.copy()

    if COMPUTE_DTW_METRICS:
        print(f"Computing {label} DTW...")

        metrics["dtw"] = compute_dtw_metrics(
            real_area=real_area, sim_area=sim_area, groups=config_data["groups"]
        )

    print(f"\n{label} area error (C-1 vector-norm method)")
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

    prefix = label.lower()
    faces = config_data["faces"]
    vmin, vmax = calculate_area_color_range([real_area, sim_area])
    difference_range = calculate_area_color_range([metrics["difference"]])
    difference_limit = max(abs(difference_range[0]), abs(difference_range[1]), EPS)

    if outputs.SAVE_INTERMEDIATE_DATA:
        save_face_definition_csv(OUTPUT_DIR / "face_definition.csv", faces)

        np.save(OUTPUT_DIR / f"{prefix}_plane_areas.npy", areas_to_plane_grids(sim_area))

    if GENERATE_AREA_SNAPSHOT:
        plot_plane_area_snapshot(
            safe_nanmean(real_area, axis=0),
            faces,
            OUTPUT_DIR / "real_mean_face_area.png",
            "Real Mean Face Area (time averaged)",
            vmin=vmin,
            vmax=vmax,
        )

        plot_plane_area_snapshot(
            safe_nanmean(sim_area, axis=0),
            faces,
            OUTPUT_DIR / f"{prefix}_face_area.png",
            f"{label} Face Area (time averaged)",
            vmin=vmin,
            vmax=vmax,
        )

        plot_plane_area_snapshot(
            safe_nanmean(metrics["difference"], axis=0),
            faces,
            OUTPUT_DIR / (f"{prefix}_face_area_difference.png"),
            f"{label} - Real Mean (time averaged difference)",
            vmin=-difference_limit,
            vmax=difference_limit,
            colormap_name=AREA_DIFFERENCE_COLORMAP,
        )

    if GENERATE_AREA_HEATMAP_ANIMATION:
        create_plane_area_animation(
            areas=sim_area,
            faces=faces,
            output_file=(OUTPUT_DIR / f"{prefix}_face_area.gif"),
            title=f"C-23 {label} Face Area",
            vmin=vmin,
            vmax=vmax,
            fps=AREA_HEATMAP_FPS,
            max_frames=AREA_HEATMAP_MAX_FRAMES,
        )

        create_plane_area_animation(
            areas=metrics["difference"],
            faces=faces,
            output_file=(OUTPUT_DIR / (f"{prefix}_face_area_difference.gif")),
            title=f"C-23 {label} - Real Mean",
            vmin=-difference_limit,
            vmax=difference_limit,
            fps=AREA_HEATMAP_FPS,
            max_frames=AREA_HEATMAP_MAX_FRAMES,
            colormap_name=AREA_DIFFERENCE_COLORMAP,
        )

    if outputs.SAVE_DTW_DETAILS and "dtw" in metrics:
        outputs.save_dtw_details(OUTPUT_DIR, label, metrics)

    return metrics


# Evaluation entry point
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("C-23 Triangle Face Area Analysis")
    print("=" * 70)
    print(
        "Error metric: C-1 vector norm\n"
        "  RMSE = sqrt(mean_f(||d_f||^2))\n"
        "  DTW = sum_k(||d_k||) / path length\n"
        "  where d is the per-frame 12-triangle area-difference vector\n"
        f"Area unit: {AREA_UNIT_LABEL}"
        f" (coordinates are converted to {LENGTH_UNIT_LABEL} )"
    )

    # Load the geometry and measured trajectories.
    config_raw = load_json(CONFIG_FILE)
    config_data = load_config(config_raw)
    real_bundle = load_all_real_area_trajectories(config_data=config_data)

    if outputs.SAVE_MARKER_BINDING:
        outputs.save_csv(OUTPUT_DIR / "real_marker_binding.csv", real_bundle["binding_rows"])

    real_area_stack = align_area_trajectories(real_bundle["areas"], real_bundle["names"])
    mean_result = compute_mean_real_area(real_area_stack)
    real_mean_area = mean_result["mean"]

    real_baseline = evaluate_real_trajectories(
        stacked=real_area_stack,
        names=real_bundle["names"],
        mean_area=real_mean_area,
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
            sim_file=sim_file, label=label, real_mean_area=real_mean_area, config_data=config_data
        )

        results.append((label, metrics))

    if not results:
        raise FileNotFoundError("No simulation files are available for the active simulators.")

    # Summarize results and generate plots.
    outputs.report_deformation(OUTPUT_DIR, results, real_baseline, "face")
    if outputs.SAVE_INTERMEDIATE_DATA:
        outputs.save_intermediate(
            OUTPUT_DIR, results, real_baseline, real_area_stack, mean_result, "area", "face"
        )

    baseline_for_plot = real_baseline if PLOT_REAL_BASELINE else None

    if PLOT_RESULTS:
        plot_frame_error_comparison(results, real_baseline=baseline_for_plot)

        plot_face_error_comparison(results, real_baseline=baseline_for_plot)

        plot_group_error_comparison(results, real_baseline=baseline_for_plot)

        if PLOT_REAL_BASELINE:
            plot_real_baseline_rmse(real_baseline, results)

            if COMPUTE_DTW_METRICS:
                plot_real_baseline_dtw(real_baseline, results)

        if COMPUTE_DTW_METRICS:
            plot_dtw_alignment_paths(results)

    plot_mean_trajectory_comparison(
        real_trajectory_stack=real_area_stack,
        results=results,
        state_label="Triangle Area",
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
