
import json
import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import warp as wp
import newton
import newton.examples
import newton.solvers


task = "default"
material = "nylon"
data_material = {
    "oxford": "Oxford fabric", "leather": "synthetic leather", "nylon": "nylon taslan",
    "cotton": "rayon", "satin": "satin", "suit": "uniform cloth",
}.get(material, material)
trial = "1"

CONFIG = {
    "json": "../../../metadata/textile/textile flinging.json",
    "output": f"../../../results/newton/textile flinging/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/textile/textile flinging/json/{data_material}/{trial}.json",
    "mjcf_dir": "../../../assets/mjcf",

    "task": task,
    "material":   material,
    "trial":      trial,
    "physics_dt": 1.0 / 180,

    "cloth_iterations": 10,

    "self_contact_radius": 0.002,
    "self_contact_margin": 0.0035,
    "soft_contact_ke": 1.0e3,
    "soft_contact_kd": 1.0e-1,
    "soft_contact_mu": 0.2,
    "bvh_rebuild_frames": 10,
    "max_speed_abort": 100.0,

    "marker_match_tol": 1e-2,

    "attach_edge_key": None,

    "no_record": False,
}


_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(path, *, base_dir: Path = _SCRIPT_DIR) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p).resolve()


ROD_MOTION_KEY = "rod"


wp.init()
M_TO_MM = 1000.0

DIM_TO_CHANNELS: Dict[str, List[str]] = {
    "translation":      ["x", "y", "z"],
    "orientation":      ["roll", "pitch", "yaw"],
    "linear_velocity":  ["vx", "vy", "vz"],
    "angular_velocity": ["wx", "wy", "wz"],
    "x": ["x"], "y": ["y"], "z": ["z"],
    "roll": ["roll"], "pitch": ["pitch"], "yaw": ["yaw"],
    "vx": ["vx"], "vy": ["vy"], "vz": ["vz"],
    "wx": ["wx"], "wy": ["wy"], "wz": ["wz"],
}

CHANNEL_TO_DIM: Dict[str, str] = {
    "x": "translation", "y": "translation", "z": "translation",
    "roll": "orientation", "pitch": "orientation", "yaw": "orientation",
    "vx": "linear_velocity", "vy": "linear_velocity", "vz": "linear_velocity",
    "wx": "angular_velocity", "wy": "angular_velocity", "wz": "angular_velocity",
}


def _euler_to_quat(euler_deg: List[float]):
    rx, ry, rz = [math.radians(a) for a in euler_deg]
    qx = wp.quat_from_axis_angle(wp.vec3(1., 0., 0.), rx)
    qy = wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), ry)
    qz = wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), rz)
    return wp.mul(wp.mul(qz, qy), qx)


def _load_json_config(path) -> dict:
    resolved = _resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"[config] Configuration file not found: {resolved} (original path: {path})")
    with open(resolved, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_channels(dim_list: List[str]) -> List[str]:
    seen: set = set()
    channels: List[str] = []
    for d in dim_list:
        for ch in DIM_TO_CHANNELS.get(d, []):
            if ch not in seen:
                seen.add(ch)
                channels.append(ch)
    if not channels:
        raise ValueError(
            f"record.dim {dim_list!r} no valid channels after parsing.\n"
            f"Supported:translation/orientation/linear_velocity/angular_velocity "
            f"or x/y/z/roll/pitch/yaw/vx/vy/vz/wx/wy/wz"
        )
    return channels


def _resolve_material(json_data: dict, asset_name: str, requested_material: str) -> str:
    mats = json_data["assets"][asset_name]["material"]
    if requested_material in mats:
        return requested_material
    fallback = next(iter(mats))
    print(f"[Material] '{asset_name}' does not define material '{requested_material}'; falling back to '{fallback}'")
    return fallback


def _mjcf_has_joint(mjcf_path: str) -> bool:
    try:
        tree = ET.parse(mjcf_path)
        return tree.getroot().find(".//joint") is not None
    except Exception as ex:
        print(f"[MJCF] Warning: failed to parse '{mjcf_path}' ({ex}); treating it as a regular rigid body.")
        return False


def _add_rigid_entity(builder, model_file: str, pos: List[float],
                      euler: List[float], fixed: bool,
                      density: float, friction: float) -> Tuple[int, int]:
    body_start = builder.body_count
    honor_mjcf_base = _mjcf_has_joint(model_file)
    builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(density=density, mu=friction)
    builder.add_mjcf(
        model_file,
        xform    = wp.transform(wp.vec3(*pos), _euler_to_quat(euler)),
        floating = None if honor_mjcf_base else (not fixed),
    )
    return body_start, builder.body_count


def _mjcf_path(model_file: str) -> str:
    return f"{CONFIG['mjcf_dir']}/{Path(model_file).stem}.xml"


def load_obj(path) -> Tuple[List[List[float]], List[int]]:
    vertices: List[List[float]] = []
    tri_indices: List[int] = []
    resolved = _resolve_path(path)
    with open(resolved, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v":
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f":
                idx = []
                for tok in parts[1:]:
                    vi = int(tok.split("/")[0])
                    idx.append(vi - 1 if vi > 0 else len(vertices) + vi)
                for k in range(1, len(idx) - 1):
                    tri_indices.extend([idx[0], idx[k], idx[k + 1]])
    return vertices, tri_indices


def _euler_deg_to_rotmat(euler_deg: List[float]) -> np.ndarray:
    rx, ry, rz = (math.radians(a) for a in euler_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def transform_vertices_to_world(vertices: List[List[float]],
                                 pos: List[float],
                                 euler_deg: List[float]) -> np.ndarray:
    R = _euler_deg_to_rotmat(euler_deg)
    return (np.asarray(vertices, dtype=float) @ R.T) + np.asarray(pos, dtype=float)[None, :]


def get_mesh_all_edges(world_vertices: np.ndarray,
                        tol: float = 1e-3) -> Dict[str, List[int]]:
    v = np.asarray(world_vertices, dtype=float)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    return {
        "x_low":  np.where(np.abs(x - x.min()) < tol)[0].tolist(),
        "x_high": np.where(np.abs(x - x.max()) < tol)[0].tolist(),
        "y_low":  np.where(np.abs(y - y.min()) < tol)[0].tolist(),
        "y_high": np.where(np.abs(y - y.max()) < tol)[0].tolist(),
        "z_low":  np.where(np.abs(z - z.min()) < tol)[0].tolist(),
        "z_high": np.where(np.abs(z - z.max()) < tol)[0].tolist(),
    }


def _average_edge_length(vertices: np.ndarray, tri_indices: List[int]) -> float:
    lengths: List[float] = []
    for k in range(0, len(tri_indices), 3):
        a, b, c = tri_indices[k:k + 3]
        for i, j in ((a, b), (b, c), (c, a)):
            lengths.append(float(np.linalg.norm(vertices[i] - vertices[j])))
    return float(np.mean(lengths)) if lengths else 0.0


def get_marker_indices(world_vertices: np.ndarray,
                        marker_positions: List[List[float]],
                        tol: float = 1e-2) -> Tuple[List[int], List[float]]:
    verts   = np.asarray(world_vertices, dtype=float)
    targets = np.asarray(marker_positions, dtype=float)
    indices:   List[int]   = []
    distances: List[float] = []
    for i, target in enumerate(targets):
        d    = np.linalg.norm(verts - target[None, :], axis=1)
        idx  = int(np.argmin(d))
        dist = float(d[idx])
        if dist > tol:
            print(f"[Marker] warning: marker {i:02d} nearest vertex is "
                  f"{dist * 1000:.2f} mm away (tol={tol * 1000:.2f} mm)")
        indices.append(idx)
        distances.append(dist)
    if len(set(indices)) != len(indices):
        print("[Marker] warning: multiple markers matched the same vertices")
    print(f"[Marker] matched {len(indices)} markers  (tol={tol * 1000:.2f} mm)")
    return indices, distances


def _pin_particles(model, indices: List[int]) -> None:
    flags      = model.particle_flags.numpy()
    active_bit = int(newton.ParticleFlags.ACTIVE)
    for idx in indices:
        flags[idx] &= ~active_bit
    model.particle_flags.assign(flags)


def _find_attachment_edge(
    world_vertices: np.ndarray,
    rod_pos: List[float],
    edge_tol: float = 1e-3,
    override_key: Optional[str] = None,
) -> Tuple[str, List[int]]:
    edge_info = get_mesh_all_edges(world_vertices, tol=edge_tol)
    verts     = np.asarray(world_vertices, dtype=float)
    rod_arr   = np.asarray(rod_pos, dtype=float)

    print(f"[AttachEdge] rod initial position: {np.round(rod_pos, 4).tolist()}")
    centroids: Dict[str, np.ndarray] = {}
    for key, indices in edge_info.items():
        if indices:
            c = verts[indices].mean(axis=0)
            centroids[key] = c
            d = np.linalg.norm(c - rod_arr)
            print(f"[AttachEdge]   '{key}': {len(indices):>3} particles  "
                  f"center of mass={np.round(c, 4).tolist()}  dist={d:.4f} m")

    if override_key:
        if override_key not in edge_info:
            raise ValueError(
                f"CONFIG['attach_edge_key']='{override_key}' is invalid; "
                f"available: {list(edge_info)}"
            )
        print(f"[AttachEdge] manually specified: '{override_key}'  "
              f"({len(edge_info[override_key])} particles)")
        return override_key, edge_info[override_key]

    best_key  = min(centroids, key=lambda k: np.linalg.norm(centroids[k] - rod_arr))
    d_best    = np.linalg.norm(centroids[best_key] - rod_arr)
    print(f"[AttachEdge] automatic selection: '{best_key}'  "
          f"({len(edge_info[best_key])} particles, dist={d_best:.4f} m)")
    return best_key, edge_info[best_key]


class MarkerRecorder:

    def __init__(self, particle_indices: List[int], match_distances: List[float],
                 channels: List[str], fps: float, sim_dt: float) -> None:
        self.particle_indices = list(particle_indices)
        self.match_distances  = list(match_distances)
        self.marker_names = [f"marker_{i:02d}" for i in range(len(self.particle_indices))]
        self.channels = [ch for ch in channels if ch in ("x", "y", "z")]
        if not self.channels:
            raise ValueError("MarkerRecorder only supports translation channels x/y/z.")
        self.fps = fps
        self._step_interval = max(1, round(1.0 / (fps * sim_dt)))
        self._buf: Dict[str, Dict[str, List[float]]] = {
            name: {ch: [] for ch in self.channels} for name in self.marker_names
        }
        self._step = 0

    def _sample(self, state) -> None:
        particle_q = state.particle_q.numpy()
        pts_mm     = particle_q[self.particle_indices] * M_TO_MM
        col = {"x": pts_mm[:, 0], "y": pts_mm[:, 1], "z": pts_mm[:, 2]}
        for i, name in enumerate(self.marker_names):
            buf = self._buf[name]
            for ch in self.channels:
                buf[ch].append(round(float(col[ch][i]), 6))

    def record_initial(self, state) -> None:
        self._sample(state)

    def record_step(self, state) -> None:
        self._step += 1
        if self._step % self._step_interval != 0:
            return
        self._sample(state)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "translation unit": "mm",
            "fps": self.fps,
            "channels": self.channels,
            "vertex_indices": dict(zip(self.marker_names, self.particle_indices)),
            "match_distance_mm": {
                name: round(dist * M_TO_MM, 4)
                for name, dist in zip(self.marker_names, self.match_distances)
            },
        }
        out.update(self._buf)
        return out

    def save(self, path: str) -> None:
        resolved = _resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        n_frames = 0
        if self.marker_names and self.channels:
            n_frames = len(self._buf[self.marker_names[0]][self.channels[0]])
        print(f"\n[MarkerRecorder] Saved → {resolved}")
        print(f"  {len(self.marker_names)} markers × {n_frames} samples  channels={self.channels}")


class Example:

    def __init__(self, viewer) -> None:
        self.viewer = viewer
        self.frame_dt = float(CONFIG["physics_dt"])
        self.fps = 1.0 / self.frame_dt
        self.sim_substeps = 10
        self.dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0

        file_path = _resolve_path(CONFIG["json"])
        task = CONFIG["task"]
        material = CONFIG["material"]

        json_data = _load_json_config(file_path)
        task_cfg = json_data["tasks"][task]


        builder = newton.ModelBuilder()

        tex_mat_name = _resolve_material(json_data, "textile", material)
        tex_mat_cfg = json_data["assets"]["textile"]["material"][tex_mat_name]
        tex_model = json_data["assets"]["textile"]["model"]
        tex_pos = task_cfg["translation"]["textile"]
        tex_euler = task_cfg["orientation"]["textile"]

        local_verts, tri_indices = load_obj(_resolve_path(tex_model, base_dir=file_path.parent))
        world_verts = transform_vertices_to_world(local_verts, tex_pos, tex_euler)
        self._world_verts = np.asarray(world_verts, dtype=float)
        self._validate_mesh(self._world_verts, tri_indices)


        _K_s   = float(tex_mat_cfg["stretch stiffness"])
        _K_sh  = float(tex_mat_cfg["shear stiffness"])
        _k_th  = float(tex_mat_cfg["bend stiffness"])
        _t_cl  = float(tex_mat_cfg["thickness"])
        if _K_s <= 0.0 or _k_th <= 0.0 or _t_cl <= 0.0:
            raise ValueError(
                f"textile material stiffness/thickness must be positive: K_s={_K_s}, bend={_k_th}, t={_t_cl}"
            )


        _ratio = (_K_s / _K_sh) if _K_sh > 0.0 else float("inf")
        if 2.0 < _ratio < 4.0:
            _K_sh_use, _adj = _K_sh, "in-range(using actual K_sh)"
        else:
            _K_sh_use, _adj = _K_s / 2.7, "clamped(K_sh:=K_s/2.7, ratio->2.7)"
        _avg_edge_cloth = _average_edge_length(self._world_verts, tri_indices)
        tri_ke  = _K_sh_use
        tri_ka  = 2.0 * _K_sh_use * (2.0 * _K_sh_use - _K_s) / (_K_s - 4.0 * _K_sh_use)
        edge_ke = _k_th / _avg_edge_cloth
        _nu = tri_ka / (tri_ka + 2.0 * tri_ke) if (tri_ka + 2.0 * tri_ke) != 0 else 0.0
        _mode = f"nu={_nu:.3f} {_adj}"
        print(
            f"[VBD] K_s={_K_s:.3f} K_sh(json)={_K_sh:.3f} (ratio={_K_s/_K_sh if _K_sh>0 else float('inf'):.2f}) "
            f"nu={_nu:.2f} | tri_ke={tri_ke:.4f} tri_ka={tri_ka:.4f} "
            f"| bend k_theta={_k_th:.4e} avg_edge={_avg_edge_cloth:.4e} -> edge_ke={edge_ke:.4f}  {_mode}"
        )

        builder.add_cloth_mesh(
            pos=wp.vec3(0.0, 0.0, 0.0),
            rot=wp.quat_identity(),
            scale=1.0,
            vel=wp.vec3(0.0, 0.0, 0.0),
            vertices=[wp.vec3(*v) for v in self._world_verts],
            indices=tri_indices,
            density=0.2,
            tri_ke   = tri_ke,
            tri_ka   = tri_ka,
            tri_kd=2.0e-4,
            edge_ke  = edge_ke,
            edge_kd=1.0e-2,
        )
        builder.color()


        rod_reference_pos = task_cfg["translation"]["rod"]
        attach_key, attach_indices = _find_attachment_edge(
            self._world_verts,
            rod_pos=rod_reference_pos,
            override_key=CONFIG.get("attach_edge_key"),
        )
        if not attach_indices:
            raise ValueError(f"attachment edge '{attach_key}' has no particles")

        marker_positions = json_data["markers"]["translation"]
        marker_indices, marker_distances = get_marker_indices(
            self._world_verts,
            marker_positions,
            tol=float(CONFIG["marker_match_tol"]),
        )

        self.model = builder.finalize()


        _pin_particles(self.model, attach_indices)
        self._attach_indices = list(attach_indices)
        self._attach_set = set(attach_indices)


        self.model.soft_contact_ke = float(CONFIG["soft_contact_ke"])
        self.model.soft_contact_kd = float(CONFIG["soft_contact_kd"])
        self.model.soft_contact_mu = float(CONFIG["soft_contact_mu"])


        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations=int(CONFIG["cloth_iterations"]),
            particle_enable_self_contact=True,
            particle_self_contact_radius=float(CONFIG["self_contact_radius"]),
            particle_self_contact_margin=float(CONFIG["self_contact_margin"]),
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.contacts = self.model.contacts()

        initial_q = self.state_0.particle_q.numpy().copy()
        self._attach_init_q = initial_q[self._attach_indices].copy()


        driving_path = _resolve_path(CONFIG["driving_data"])
        with open(driving_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if ROD_MOTION_KEY not in data:
            raise KeyError(
                f"motion data '{driving_path}' is missing key '{ROD_MOTION_KEY}'; "
                f"actual keys={list(data.keys())}"
            )

        motion = data[ROD_MOTION_KEY]
        xyz_mm = np.column_stack(
            [
                np.asarray(motion["x"], dtype=float),
                np.asarray(motion["y"], dtype=float),
                np.asarray(motion["z"], dtype=float),
            ]
        )
        if xyz_mm.ndim != 2 or xyz_mm.shape[1] != 3 or len(xyz_mm) < 2:
            raise ValueError("Rod trajectory data must contain x, y, and z values for at least two frames.")
        if not np.all(np.isfinite(xyz_mm)):
            raise ValueError("Rod trajectory contains NaN or Inf values.")

        data_fps = float(data["FPS"])
        if data_fps <= 0.0:
            raise ValueError(f"Invalid motion data FPS: {data_fps}")

        source_t = np.arange(len(xyz_mm), dtype=float) / data_fps
        duration = float(source_t[-1])
        num_frames = max(1, int(round(duration / self.frame_dt)))
        target_t = np.minimum(
            np.arange(1, num_frames + 1, dtype=float) * self.frame_dt,
            duration,
        )

        displacement_m = (xyz_mm - xyz_mm[0]) / 1000.0
        self._drive_displacements = np.column_stack(
            [
                np.interp(target_t, source_t, displacement_m[:, axis])
                for axis in range(3)
            ]
        )
        self._num_frames = len(self._drive_displacements)
        self._step_counter = 0
        self._previous_displacement = np.zeros(3, dtype=float)

        frame_jumps = np.linalg.norm(
            np.diff(
                np.vstack([np.zeros((1, 3)), self._drive_displacements]),
                axis=0,
            ),
            axis=1,
        )
        max_jump = float(frame_jumps.max()) if len(frame_jumps) else 0.0
        print(
            f"[Drive] source={len(xyz_mm)} @ {data_fps:g} Hz, "
            f"sim_frames={self._num_frames}, "
            f"max_frame_jump={max_jump * 1000.0:.4f} mm, "
            f"max_substep_jump={max_jump / self.sim_substeps * 1000.0:.4f} mm"
        )

        record_cfg = CONFIG.get("record") or task_cfg.get("record", {})
        record_dim = list(record_cfg.get("dim", ["x", "y", "z"]))
        channels = resolve_channels(record_dim)
        record_fps = float(record_cfg.get("fps", 30))
        record_assets = record_cfg.get("assets", ["markers"])
        self.recording_enabled = (
            "markers" in record_assets and not CONFIG.get("no_record", False)
        )
        self.record_output_path = CONFIG["output"]

        print("=" * 66)
        print("  Mode       : C-13 cloth-only single-edge trajectory drive")
        print(f"  Config     : {file_path}")
        print(f"  Material   : {material} (textile={tex_mat_name})")
        print(f"  Attach edge: {attach_key}, {len(self._attach_indices)} particles")
        print("  Free edges : other three edges are fully dynamic")
        print(f"  frame_dt   : {self.frame_dt:.6f} s")
        print(f"  substeps   : {self.sim_substeps}, solver_dt={self.dt:.6f} s")
        print("  Self-contact: enabled")
        print(f"  radius     : {CONFIG['self_contact_radius']:.6f} m")
        print(f"  margin     : {CONFIG['self_contact_margin']:.6f} m")
        print(f"  BVH rebuild: every {CONFIG['bvh_rebuild_frames']} frame(s)")
        print(f"  Frames     : {self._num_frames}")
        print(f"  Output     : {_resolve_path(self.record_output_path)}")
        print("=" * 66)

        self.recorder = MarkerRecorder(
            marker_indices,
            marker_distances,
            channels,
            record_fps,
            self.dt,
        )
        if self.recording_enabled:
            self.recorder.record_initial(self.state_0)

        self._frame_counter = 0
        self._t0 = time.perf_counter()
        self._saved = False

        self.viewer.set_model(self.model)
        self._setup_camera()

    @staticmethod
    def _validate_mesh(vertices: np.ndarray, tri_indices: List[int]) -> None:
        if len(vertices) == 0:
            raise ValueError("The textile mesh has no vertices.")
        if len(tri_indices) == 0 or len(tri_indices) % 3 != 0:
            raise ValueError("The textile mesh has no valid triangles.")
        if not np.all(np.isfinite(vertices)):
            raise ValueError("Textile vertices contain NaN or Inf values.")
        if min(tri_indices) < 0 or max(tri_indices) >= len(vertices):
            raise IndexError("Textile triangle index is out of bounds.")

        degenerate = 0
        min_area = float("inf")
        for k in range(0, len(tri_indices), 3):
            ia, ib, ic = tri_indices[k:k + 3]
            a, b, c = vertices[ia], vertices[ib], vertices[ic]
            area = 0.5 * float(np.linalg.norm(np.cross(b - a, c - a)))
            min_area = min(min_area, area)
            if area < 1.0e-12:
                degenerate += 1

        bbox = vertices.max(axis=0) - vertices.min(axis=0)
        avg_edge = _average_edge_length(vertices, tri_indices)
        print(
            f"[MeshCheck] vertices={len(vertices)}, "
            f"triangles={len(tri_indices) // 3}, "
            f"bbox={np.round(bbox, 6).tolist()} m, "
            f"avg_edge={avg_edge:.6e} m, "
            f"min_area={min_area:.6e}, degenerate={degenerate}"
        )
        if degenerate:
            raise ValueError(f"textile mesh contains {degenerate} degenerate triangles")

    def _setup_camera(self) -> None:
        if not hasattr(self.viewer, "set_camera"):
            return
        dist = 1.2
        s = 1.0 / math.sqrt(3.0)
        self.viewer.set_camera(
            wp.vec3(dist * s, dist * s, dist * s),
            math.degrees(math.asin(-s)),
            math.degrees(math.atan2(-s, -s)),
        )

    def _write_attachment_state(
        self,
        state,
        displacement: np.ndarray,
        velocity: np.ndarray,
    ) -> None:
        q = state.particle_q.numpy()
        q[self._attach_indices] = self._attach_init_q + displacement
        state.particle_q.assign(q)

        qd = state.particle_qd.numpy()


        qd[self._attach_indices] = velocity
        state.particle_qd.assign(qd)

    def _check_stability(self, frame_idx: int, substep_idx: int) -> None:
        q = self.state_0.particle_q.numpy()
        qd = self.state_0.particle_qd.numpy()

        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(qd)):
            raise FloatingPointError(
                f"Particle state contains NaN or Inf: frame={frame_idx}, substep={substep_idx}"
            )

        speed = np.linalg.norm(qd, axis=1)
        idx = int(np.argmax(speed))
        vmax = float(speed[idx])
        max_speed_abort = float(CONFIG.get("max_speed_abort", 100.0))
        if vmax > max_speed_abort:
            raise RuntimeError(
                f"Simulation diverged: frame={frame_idx}, substep={substep_idx}, "
                f"particle={idx}, speed={vmax:.3f} m/s, "
                f"attach={idx in self._attach_set}, q={q[idx].tolist()}"
            )

    def step(self) -> None:
        if self._step_counter < self._num_frames:
            target = self._drive_displacements[self._step_counter]
        else:
            target = self._previous_displacement.copy()

        start = self._previous_displacement.copy()
        frame_velocity = (target - start) / self.frame_dt


        self._write_attachment_state(self.state_0, start, frame_velocity)
        self._write_attachment_state(self.state_1, start, frame_velocity)
        self.model.collide(self.state_0, self.contacts)

        rebuild_every = max(1, int(CONFIG.get("bvh_rebuild_frames", 10)))
        if self._frame_counter % rebuild_every == 0:
            self.solver.rebuild_bvh(self.state_0)
        else:


            pass

        for substep_idx in range(self.sim_substeps):
            alpha = (substep_idx + 1) / self.sim_substeps
            displacement = (1.0 - alpha) * start + alpha * target


            self._write_attachment_state(
                self.state_0,
                displacement,
                frame_velocity,
            )
            self._write_attachment_state(
                self.state_1,
                displacement,
                frame_velocity,
            )

            self.state_0.clear_forces()
            if hasattr(self.viewer, "apply_forces"):
                self.viewer.apply_forces(self.state_0)

            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0


            self._write_attachment_state(
                self.state_0,
                displacement,
                frame_velocity,
            )

            self._check_stability(self._step_counter, substep_idx)

            if self.recording_enabled:
                self.recorder.record_step(self.state_0)

        self._previous_displacement = target.copy()
        self._step_counter += 1
        self.sim_time += self.frame_dt
        self._frame_counter += 1

        if self._num_frames:
            log_interval = max(1, self._num_frames // 10)
            if (
                self._frame_counter % log_interval == 0
                or self._frame_counter == self._num_frames
            ):
                elapsed = time.perf_counter() - self._t0
                eta = (
                    elapsed / max(self._frame_counter, 1)
                ) * max(self._num_frames - self._frame_counter, 0)
                print(
                    f"  {100.0 * self._frame_counter / self._num_frames:5.1f}%  "
                    f"frame {self._frame_counter:>6}/{self._num_frames}  "
                    f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s"
                )

            if (
                self._frame_counter == self._num_frames
                and self.recording_enabled
                and not self._saved
            ):
                self.recorder.save(self.record_output_path)
                self._saved = True

    def render(self) -> None:
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    viewer, args = newton.examples.init(parser)

    example = Example(viewer)
    args.num_frames = example._num_frames

    try:
        newton.examples.run(example, args)
    finally:
        if example.recording_enabled and not example._saved:
            example.recorder.save(example.record_output_path)
