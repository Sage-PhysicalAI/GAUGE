
import json
import math
import time
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import warp as wp
import newton
import newton.examples
from newton.solvers import SolverImplicitMPM


task = "default"
material = "soft"
trial = "1"

CONFIG = {
    "json": "../../../metadata/deformable/foam bending.json",
    "output": f"../../../results/newton/foam bending/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/deformable/foam bending/json/{material}/{trial}.json",
    "mjcf_dir": "../../../assets/mjcf",

    "task": task,
    "material":   material,
    "trial":      trial,
    "physics_dt": 1.0 / 900,

    "voxel_size":    8.0e-3,
    "substeps":      1,
    "gravity":       [0.0, 0.0, -9.81],
    "damping":       0.001,
    "max_iterations": 250,
    "tolerance":     1.0e-6,

    "collider_velocity_mode": "backward",

    "grid_padding": 2,

    "project_outside": False,

    "marker_match_tol": 1e-2,
    "no_record":        False,
}


_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(path, *, base_dir: Path = _SCRIPT_DIR) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p).resolve()


DRIVEN_MOTION_KEY = "cube"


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


def _load_json_config(path) -> dict:
    resolved = _resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"[config] configuration file not found: {resolved}")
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
        raise ValueError(f"record.dim {dim_list!r} no valid channels after parsing.")
    return channels


def _resolve_material(json_data: dict, asset_name: str, requested_material: str) -> str:
    mats = json_data["assets"][asset_name]["material"]
    if requested_material in mats:
        return requested_material
    fallback = next(iter(mats))
    print(f"[Material] '{asset_name}' does not define material '{requested_material}'; falling back to '{fallback}'")
    return fallback


def _euler_to_quat(euler_deg: List[float]):
    rx, ry, rz = [math.radians(a) for a in euler_deg]
    qx = wp.quat_from_axis_angle(wp.vec3(1., 0., 0.), rx)
    qy = wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), ry)
    qz = wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), rz)
    return wp.mul(wp.mul(qz, qy), qx)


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


def _get_foam_aabb_from_mjcf(mjcf_path: Path,
                              pos: List[float],
                              euler_deg: List[float]) -> Tuple[np.ndarray, np.ndarray]:
    import trimesh

    tree = ET.parse(mjcf_path)
    for mesh_elem in tree.getroot().findall(".//mesh"):
        obj_rel = mesh_elem.get("file")
        if obj_rel:
            obj_abs = _resolve_path(obj_rel, base_dir=mjcf_path.parent)
            mesh    = trimesh.load(str(obj_abs), force="mesh")
            verts   = np.asarray(mesh.vertices, dtype=float)
            R = _euler_deg_to_rotmat(euler_deg)
            world_v = (verts @ R.T) + np.asarray(pos, dtype=float)[None, :]
            return world_v.min(axis=0), world_v.max(axis=0)

    raise ValueError(f"Foam MJCF does not reference a mesh file: {mjcf_path}")


def _euler_deg_to_rotmat(euler_deg: List[float]) -> np.ndarray:
    rx, ry, rz = (math.radians(a) for a in euler_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def transform_vertices_to_world(vertices: np.ndarray,
                                 pos: List[float],
                                 euler_deg: List[float]) -> np.ndarray:
    R = _euler_deg_to_rotmat(euler_deg)
    return (vertices @ R.T) + np.asarray(pos, dtype=float)[None, :]


def get_marker_indices(particle_positions: np.ndarray,
                        marker_positions: List[List[float]],
                        tol: float = 1e-2) -> Tuple[List[int], List[float]]:
    particles = np.asarray(particle_positions, dtype=float)
    targets   = np.asarray(marker_positions, dtype=float)
    indices:   List[int]   = []
    distances: List[float] = []
    for i, target in enumerate(targets):
        d    = np.linalg.norm(particles - target[None, :], axis=1)
        idx  = int(np.argmin(d))
        dist = float(d[idx])
        if dist > tol:
            print(f"[Marker] warning: marker {i:02d} nearest particle is "
                  f"{dist * 1000:.2f} mm away (tol={tol * 1000:.2f} mm)")
        indices.append(idx)
        distances.append(dist)
    if len(set(indices)) != len(indices):
        print("[Marker] warning: multiple markers matched the same particle")
    print(f"[Marker] matched {len(indices)} markers  (tol={tol * 1000:.2f} mm)")
    return indices, distances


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
        q_np   = state.particle_q.numpy()
        pts_mm = q_np[self.particle_indices] * M_TO_MM
        col    = {"x": pts_mm[:, 0], "y": pts_mm[:, 1], "z": pts_mm[:, 2]}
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
            "fps":      self.fps,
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

        self.frame_dt     = CONFIG["physics_dt"]
        self.fps          = round(1.0 / self.frame_dt)
        self.sim_substeps = int(CONFIG["substeps"])
        self.sim_dt       = self.frame_dt / self.sim_substeps
        self.sim_time     = 0.0

        file_path = CONFIG["json"]
        task      = CONFIG["task"]
        material  = CONFIG["material"]

        json_data = _load_json_config(file_path)
        task_cfg  = json_data["tasks"][task]


        foam_mat_name = _resolve_material(json_data, "foam", material)
        foam_mat_cfg  = json_data["assets"]["foam"]["material"][foam_mat_name]
        foam_model    = json_data["assets"]["foam"]["model"]
        foam_pos      = task_cfg["translation"]["foam"]
        foam_euler    = task_cfg["orientation"]["foam"]

        foam_density = float(foam_mat_cfg["density"])
        foam_young   = float(foam_mat_cfg["young"])
        foam_poisson = float(foam_mat_cfg["poisson"])
        foam_friction = float(foam_mat_cfg["friction"])
        voxel_size   = float(CONFIG["voxel_size"])

        print(f"[Foam material] {foam_mat_name}: "
              f"E={foam_young:.0f} Pa  ν={foam_poisson}  ρ={foam_density} kg/m³  "
              f"f={foam_friction:.4f} (nonzero; cube-foam contact is active)")

        foam_xml  = _resolve_path(_mjcf_path(foam_model))
        foam_lo, foam_hi = _get_foam_aabb_from_mjcf(foam_xml, foam_pos, foam_euler)

        print(f"[Foam AABB] lo={np.round(foam_lo, 4).tolist()}")
        print(f"[Foam AABB] hi={np.round(foam_hi, 4).tolist()}")
        print(f"[Foam AABB] size={np.round(foam_hi - foam_lo, 4).tolist()} m")
        print(f"[Foam AABB] long axis: Y (foam is rotated 90 degrees; base-1 is at y_min and base-2 is at y_max)")


        builder = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(builder)


        b1_mat = next(iter(json_data["assets"]["base-1"]["material"].values()))
        _add_rigid_entity(
            builder,
            model_file = str(_resolve_path(_mjcf_path(json_data["assets"]["base-1"]["model"]))),
            pos        = task_cfg["translation"]["base-1"],
            euler      = task_cfg["orientation"].get("base-1", [0, 0, 0]),
            fixed      = task_cfg["fixed"].get("base-1", True),
            density    = 1000.0,
            friction   = float(b1_mat.get("friction", 0.01)),
        )


        b2_mat = next(iter(json_data["assets"]["base-2"]["material"].values()))
        _add_rigid_entity(
            builder,
            model_file = str(_resolve_path(_mjcf_path(json_data["assets"]["base-2"]["model"]))),
            pos        = task_cfg["translation"]["base-2"],
            euler      = task_cfg["orientation"].get("base-2", [0, 0, 0]),
            fixed      = task_cfg["fixed"].get("base-2", True),
            density    = 1000.0,
            friction   = float(b2_mat.get("friction", 0.01)),
        )


        cube_mat = next(iter(json_data["assets"]["cube"]["material"].values()))
        cube_start, cube_end = _add_rigid_entity(
            builder,
            model_file = str(_resolve_path(_mjcf_path(json_data["assets"]["cube"]["model"]))),
            pos        = task_cfg["translation"]["cube"],
            euler      = task_cfg["orientation"].get("cube", [0, 0, 0]),
            fixed      = task_cfg["fixed"].get("cube", False),
            density    = 1000.0,
            friction   = float(cube_mat.get("friction", 0.01)),
        )

        if cube_end <= cube_start:
            raise RuntimeError(
                "The cube MJCF did not create a rigid body (body_count did not increase). "
                f"Body range: [{cube_start}, {cube_end}). Check cube.xml."
            )
        if cube_end - cube_start > 1:
            print(f"[Cube] Warning: The cube MJCF generated {cube_end - cube_start} bodies; "
                  f"the last body (index {cube_end - 1}) will be driven. Verify that this is expected.")
        self._cube_body_idx     = cube_end - 1
        self._cube_json_pos     = np.array(task_cfg["translation"]["cube"], dtype=float)
        self._cube_initial_pos  = self._cube_json_pos.copy()


        particles_per_cell = 2
        particle_res = np.array(
            np.ceil(particles_per_cell * (foam_hi - foam_lo) / voxel_size),
            dtype=int,
        )
        cell_size   = (foam_hi - foam_lo) / (particle_res + 1)
        cell_volume = float(np.prod(cell_size))
        radius      = float(np.cbrt(cell_volume) * 0.5)
        part_mass   = cell_volume * foam_density

        builder.add_particle_grid(
            pos         = wp.vec3(float(foam_lo[0]), float(foam_lo[1]), float(foam_lo[2])),
            rot         = wp.quat_identity(),
            vel         = wp.vec3(0.0, 0.0, 0.0),
            dim_x       = int(particle_res[0]) + 1,
            dim_y       = int(particle_res[1]) + 1,
            dim_z       = int(particle_res[2]) + 1,
            cell_x      = float(cell_size[0]),
            cell_y      = float(cell_size[1]),
            cell_z      = float(cell_size[2]),
            mass        = part_mass,
            jitter      = 0.0,
            radius_mean = radius,
        )

        self.model = builder.finalize()
        self.model.set_gravity(CONFIG["gravity"])


        self.model.mpm.young_modulus.fill_(foam_young)
        self.model.mpm.poisson_ratio.fill_(foam_poisson)
        self.model.mpm.damping.fill_(float(CONFIG["damping"]))
        self.model.mpm.tensile_yield_ratio.fill_(1.0)


        q_np = self.model.particle_q.numpy()

        fixed_mask = np.logical_or(
            q_np[:, 1] < foam_lo[1] + 0.5 * voxel_size,
            q_np[:, 1] > foam_hi[1] - 0.5 * voxel_size,
        )


        boundary_wp = wp.array(
            np.flatnonzero(fixed_mask).astype(np.int32),
            dtype=wp.int32, device=self.model.device,
        )
        self.model.particle_mass[boundary_wp].fill_(0.0)

        n_total = q_np.shape[0]
        n_fixed = int(fixed_mask.sum())
        print(f"[Particles] total={n_total}  "
              f"fixed(base-1+base-2)={n_fixed}  free={n_total - n_fixed}")
        print(f"[Particles] no kinematic particles--cube driven through rigid-deformable contact foam")


        mpm_cfg = SolverImplicitMPM.Config()
        mpm_cfg.warmstart_mode = "particles"
        mpm_cfg.voxel_size     = voxel_size
        mpm_cfg.max_iterations = int(CONFIG["max_iterations"])
        mpm_cfg.tolerance      = float(CONFIG["tolerance"])
        for attr, val in [
            ("solver",             "gs"),
            ("integration_scheme", "pic"),
            ("strain_basis",       "P1d"),
            ("velocity_basis",     "Q1"),

            ("collider_velocity_mode", str(CONFIG["collider_velocity_mode"])),
            ("grid_padding",           int(CONFIG["grid_padding"])),
        ]:
            if hasattr(mpm_cfg, attr):
                setattr(mpm_cfg, attr, val)
            else:
                print(f"[MPM] The current Newton Config does not support '{attr}'; skipping it.")

        self.solver  = SolverImplicitMPM(self.model, config=mpm_cfg)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()


        self._setup_kinematic_collider()


        cube_q0 = np.array(self.state_0.body_q.numpy()[self._cube_body_idx], dtype=float)
        self._cube_initial_pos = cube_q0[0:3].copy()
        delta = self._cube_initial_pos - self._cube_json_pos
        print(f"[Cube] body_q(real) = {np.round(self._cube_initial_pos, 5).tolist()}")
        print(f"[Cube] json  target = {np.round(self._cube_json_pos, 5).tolist()}")
        if np.linalg.norm(delta) > 1e-9:
            print(f"[Cube] ⚠️ the difference is {np.round(delta * M_TO_MM, 3).tolist()} mm"
                  f"(the local root-node offset in the MJCF); the trajectory now uses the actual body_q as its starting point.")


        marker_positions = json_data["markers"]["translation"]
        marker_indices, marker_distances = get_marker_indices(
            q_np, marker_positions, tol=CONFIG["marker_match_tol"]
        )


        driving_path = _resolve_path(CONFIG["driving_data"])
        with open(driving_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if DRIVEN_MOTION_KEY not in data:
            raise KeyError(
                f"motion data '{driving_path}' is missing key '{DRIVEN_MOTION_KEY}'; "
                f"available keys: {list(data.keys())}; configure DRIVEN_MOTION_KEY to match an available key."
            )
        x, y, z  = (data[DRIVEN_MOTION_KEY]["x"],
                    data[DRIVEN_MOTION_KEY]["y"],
                    data[DRIVEN_MOTION_KEY]["z"])
        data_fps = float(data["FPS"])
        substeps_per_seg = max(1, round(self.fps / data_fps))

        vx = [(x[m] - x[m - 1]) / 1000.0 * data_fps for m in range(1, len(x))]
        vy = [(y[m] - y[m - 1]) / 1000.0 * data_fps for m in range(1, len(y))]
        vz = [(z[m] - z[m - 1]) / 1000.0 * data_fps for m in range(1, len(z))]
        v_max = max((vx[i]**2 + vy[i]**2 + vz[i]**2)**0.5 for i in range(len(vx)))
        print(f"[Motion] read {len(x)} frames of '{DRIVEN_MOTION_KEY}' data; "
              f"Compute {len(vx)} velocity segments  fps={data_fps}  |v|max={v_max:.3f} m/s")


        cube_positions:  List[np.ndarray] = [self._cube_initial_pos.copy()]
        cube_velocities: List[np.ndarray] = []
        cur = self._cube_initial_pos.copy()
        for i in range(len(vx)):
            v = np.array([vx[i], vy[i], vz[i]], dtype=float)
            for _ in range(substeps_per_seg):
                cur = cur + v * self.frame_dt
                cube_positions.append(cur.copy())
                cube_velocities.append(v.copy())
        self._cube_positions  = cube_positions
        self._cube_velocities = cube_velocities
        self._num_frames      = max(1, len(self._cube_velocities))
        self._step_counter    = 0
        self._fwd_mode        = (str(CONFIG["collider_velocity_mode"]) == "forward")
        self._project_outside = bool(CONFIG.get("project_outside", False)) and hasattr(
            self.solver, "project_outside"
        )


        record_cfg    = CONFIG.get("record") or task_cfg.get("record", {})
        record_dim    = list(record_cfg.get("dim", ["x", "y", "z"]))
        channels      = resolve_channels(record_dim)
        record_fps    = float(record_cfg.get("fps", 30))
        record_assets = record_cfg.get("assets", ["markers"])

        self.recording_enabled  = (
            "markers" in record_assets and not CONFIG.get("no_record", False)
        )
        self.record_output_path = CONFIG["output"]

        dz_total = (z[-1] - z[0]) / 1000.0 * 1000
        print("=" * 60)
        print(f"  Config     : {_resolve_path(file_path)}")
        print(f"  Task       : {task}  (indentation, both ends fixed)")
        print(f"  Material   : {material}  (foam_mat={foam_mat_name})")
        print(f"  foam E={foam_young:.0f} Pa  ν={foam_poisson}  ρ={foam_density} kg/m³")
        print(f"  Cube drive : '{DRIVEN_MOTION_KEY}'  z_total={dz_total:+.2f} mm  "
              f"({self._num_frames} steps)")
        print(f"  MPM        : voxel={voxel_size:.4f} m  "
              f"particles={n_total}  substeps={self.sim_substeps}")
        print(f"  Collider   : kinematic(body_mass=0)  "
              f"velocity_mode={CONFIG['collider_velocity_mode']}  "
              f"grid_padding={CONFIG['grid_padding']}  "
              f"project_outside={self._project_outside}")
        print(f"  Markers    : {len(marker_positions)} @ {record_fps} Hz"
              f"{'  [disabled]' if not self.recording_enabled else ''}")
        print(f"  Frames     : {self._num_frames}  (fps={self.fps}, sim_dt={self.sim_dt:.5f}s)")
        print(f"  Output     : {_resolve_path(self.record_output_path)}")
        print("=" * 60)

        self.recorder = MarkerRecorder(
            marker_indices, marker_distances, channels,
            record_fps, self.frame_dt,
        )
        if self.recording_enabled:
            self.recorder.record_initial(self.state_0)

        self._t0    = time.perf_counter()
        self._saved = False


        self.viewer.set_model(self.model)
        if hasattr(self.viewer, "set_camera"):

            self.viewer.set_camera(
                pos   = wp.vec3(0.42, 0.39, -0.10),
                pitch = 15.0,
                yaw   = 0.0,
            )
        self.viewer.show_particles = True
        self.particle_colors = wp.full(
            shape  = self.model.particle_count,
            value  = wp.vec3(0.2, 0.45, 0.8),
            device = self.model.device,
        )

        self.capture()


    def _setup_kinematic_collider(self) -> None:
        if not hasattr(self.solver, "setup_collider"):
            print("[Collider] ⚠️ the current Newton version has no solver.setup_collider(); "
                  "the cube is still treated as a compliant collider, so contact will be noticeably soft.")
            return

        zero_mass = wp.zeros_like(self.model.body_mass)
        try:
            self.solver.setup_collider(
                body_mass = zero_mass,
                body_q    = self.state_0.body_q,
            )
        except TypeError:

            self.solver.setup_collider(body_mass=zero_mass)


        mpm_model = getattr(self.solver, "_mpm_model", None)
        if mpm_model is not None:
            compliant = getattr(mpm_model, "has_compliant_colliders", None)
            min_mass  = getattr(mpm_model, "min_collider_mass", None)
            print(f"[Collider] kinematic registration complete  min_collider_mass={min_mass}  "
                  f"has_compliant_colliders={compliant}")
            if compliant:
                print("[Collider] ⚠️ a compliant collider is still present, so contact forces will push the cube; "
                      "check whether all body_mass values are actually 0.")


    def capture(self) -> None:
        self.graph = None
        if wp.get_device().is_cuda and self.solver.grid_type == "fixed":
            if self.sim_substeps % 2 != 0:
                warnings.warn(
                    f"sim_substeps={self.sim_substeps} is odd; CUDA graph capture cannot be enabled. "
                    "Use substeps=2.",
                    stacklevel=2,
                )
            else:
                with wp.ScopedCapture() as cap:
                    self.simulate()
                self.graph = cap.graph


    def simulate(self) -> None:
        for _ in range(self.sim_substeps):
            self.solver.step(self.state_0, self.state_1, None, None, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _set_cube_state(self, pos: np.ndarray,
                        vel: Optional[np.ndarray] = None) -> None:
        bq = self.state_0.body_q.numpy()
        bq[self._cube_body_idx][0:3] = pos
        self.state_0.body_q.assign(bq)

        if self._fwd_mode and vel is not None and self.state_0.body_qd is not None:
            bqd = self.state_0.body_qd.numpy()
            bqd[self._cube_body_idx] = (
                float(vel[0]), float(vel[1]), float(vel[2]), 0.0, 0.0, 0.0
            )
            self.state_0.body_qd.assign(bqd)

    def step(self) -> None:
        k = self._step_counter
        has_target = k < len(self._cube_velocities)

        if has_target:
            target_vel = self._cube_velocities[k]


            target_pos = (self._cube_positions[k] if self._fwd_mode
                          else self._cube_positions[k + 1])
        else:
            target_pos = None
            target_vel = None


        if target_pos is not None:
            self._set_cube_state(target_pos, target_vel)


        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()


        if self._project_outside:
            self.solver.project_outside(self.state_0, self.state_0, self.frame_dt)


        if target_pos is not None:
            self._set_cube_state(target_pos, target_vel)


        self._step_counter += 1
        self.sim_time += self.frame_dt

        if self.recording_enabled:
            self.recorder.record_step(self.state_0)

        if self._num_frames:
            log_interval = max(1, self._num_frames // 10)
            if (self._step_counter % log_interval == 0
                    or self._step_counter == self._num_frames):
                elapsed = time.perf_counter() - self._t0
                eta = (elapsed / max(self._step_counter, 1)) * (
                    self._num_frames - self._step_counter
                )
                idx = min(self._step_counter, len(self._cube_positions) - 1)
                cube_z_mm = float(self._cube_positions[idx][2]) * M_TO_MM
                print(f"  {100.0 * self._step_counter / self._num_frames:5.1f}%  "
                      f"frame {self._step_counter:>6}/{self._num_frames}  "
                      f"cube_z={cube_z_mm:.2f}mm  "
                      f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")

            if (self._step_counter == self._num_frames
                    and self.recording_enabled and not self._saved):
                self.recorder.save(self.record_output_path)
                self._saved = True

    def render(self) -> None:
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_points(
            name   = "/model/particles",
            points = self.state_0.particle_q,
            radii  = self.model.particle_radius,
            colors = self.particle_colors,
        )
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
