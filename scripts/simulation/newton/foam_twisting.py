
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
material = "hard"
trial = "1"

CONFIG = {
    "json": "../../../metadata/deformable/foam twisting.json",
    "output": f"../../../results/newton/foam twisting/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/deformable/foam twisting/json/{material}/{trial}.json",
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

    "marker_match_tol": 1e-2,
    "no_record":        False,
}


_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(path, *, base_dir: Path = _SCRIPT_DIR) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p).resolve()


BASE2_MOTION_KEY = "base"

wp.init()
M_TO_MM     = 1000.0
DEG_TO_RAD  = math.pi / 180.0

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


def _wrap_deg(delta: float) -> float:
    return (delta + 180.0) % 360.0 - 180.0

@wp.kernel


def apply_twist(
    indices:      wp.array[wp.int32],
    init_pos:     wp.array[wp.vec3],
    center:       wp.vec3,
    out_pos:      wp.array[wp.vec3],
    out_vel:      wp.array[wp.vec3],
    out_vel_grad: wp.array[wp.mat33],
    angle:        float,
    ang_vel:      float,
):
    tid = wp.tid()
    idx = indices[tid]

    rel = init_pos[tid] - center

    cos_a = wp.cos(angle)
    sin_a = wp.sin(angle)
    rot_rel = wp.vec3(
        cos_a * rel[0] - sin_a * rel[1],
        sin_a * rel[0] + cos_a * rel[1],
        rel[2],
    )

    out_pos[idx] = center + rot_rel

    out_vel[idx] = wp.vec3(
        -ang_vel * rot_rel[1],
         ang_vel * rot_rel[0],
         0.0,
    )

    out_vel_grad[idx] = wp.mat33(
         0.0, -ang_vel, 0.0,
         ang_vel, 0.0, 0.0,
         0.0,     0.0, 0.0,
    )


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
        voxel_size   = float(CONFIG["voxel_size"])

        print(f"[Foam material] {foam_mat_name}: "
              f"E={foam_young:.0f} Pa  ν={foam_poisson}  ρ={foam_density} kg/m³")

        foam_xml  = _resolve_path(_mjcf_path(foam_model))
        foam_lo, foam_hi = _get_foam_aabb_from_mjcf(foam_xml, foam_pos, foam_euler)

        print(f"[Foam AABB] lo={np.round(foam_lo, 4).tolist()}")
        print(f"[Foam AABB] hi={np.round(foam_hi, 4).tolist()}")
        print(f"[Foam AABB] size={np.round(foam_hi - foam_lo, 4).tolist()} m")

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
        _, b2_end = _add_rigid_entity(
            builder,
            model_file = str(_resolve_path(_mjcf_path(json_data["assets"]["base-2"]["model"]))),
            pos        = task_cfg["translation"]["base-2"],
            euler      = task_cfg["orientation"].get("base-2", [0, 0, 0]),
            fixed      = task_cfg["fixed"].get("base-2", False),
            density    = 1000.0,
            friction   = float(b2_mat.get("friction", 0.01)),
        )
        self._base2_body_idx = b2_end - 1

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

        fixed_mask     = q_np[:, 2] < foam_lo[2] + 0.5 * voxel_size
        kinematic_mask = q_np[:, 2] > foam_hi[2] - 0.5 * voxel_size

        all_boundary = np.logical_or(fixed_mask, kinematic_mask)
        boundary_wp  = wp.array(
            np.flatnonzero(all_boundary).astype(np.int32),
            dtype=wp.int32, device=self.model.device,
        )
        self.model.particle_mass[boundary_wp].fill_(0.0)

        n_total = q_np.shape[0]
        n_fixed = int(fixed_mask.sum())
        n_kine  = int(kinematic_mask.sum())
        print(f"[Particles] total={n_total}  "
              f"fixed(base-1)={n_fixed}  kinematic(base-2)={n_kine}  "
              f"free={n_total - n_fixed - n_kine}")

        self._base2_indices  = wp.array(
            np.flatnonzero(kinematic_mask).astype(np.int32),
            dtype=wp.int32, device=self.model.device,
        )
        self._base2_init_pos = wp.array(
            q_np[kinematic_mask],
            dtype=wp.vec3, device=self.model.device,
        )

        b2_pos = task_cfg["translation"]["base-2"]
        self._base2_center       = wp.vec3(float(b2_pos[0]), float(b2_pos[1]), float(b2_pos[2]))
        self._base2_initial_pos  = np.array(b2_pos, dtype=float)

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
        ]:
            if hasattr(mpm_cfg, attr):
                setattr(mpm_cfg, attr, val)

        self.solver  = SolverImplicitMPM(self.model, config=mpm_cfg)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()

        marker_positions = json_data["markers"]["translation"]
        marker_indices, marker_distances = get_marker_indices(
            q_np, marker_positions, tol=CONFIG["marker_match_tol"]
        )

        driving_path = _resolve_path(CONFIG["driving_data"])
        with open(driving_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if BASE2_MOTION_KEY not in data:
            raise KeyError(
                f"motion data '{driving_path}' is missing key '{BASE2_MOTION_KEY}'; "
                f"available keys: {list(data.keys())}; configure BASE2_MOTION_KEY to match an available key."
            )
        if "ez" not in data[BASE2_MOTION_KEY]:
            raise KeyError(
                f"motion data '{driving_path}' of '{BASE2_MOTION_KEY}' is missing angle channel 'ez'; "
                f"available channels: {list(data[BASE2_MOTION_KEY].keys())}."
            )

        ez       = data[BASE2_MOTION_KEY]["ez"]
        data_fps = float(data["FPS"])
        substeps_per_seg = max(1, round(self.fps / data_fps))

        wz_deg_s = [_wrap_deg(ez[m] - ez[m - 1]) * data_fps for m in range(1, len(ez))]
        wz_rad_s = [w * DEG_TO_RAD for w in wz_deg_s]
        w_max_deg = max(abs(w) for w in wz_deg_s) if wz_deg_s else 0.0
        print(f"[Motion] read {len(ez)} frames of '{BASE2_MOTION_KEY}.ez';"
              f"Compute {len(wz_deg_s)} angular-velocity segments  fps={data_fps}  "
              f"|ω|max={w_max_deg:.3f} deg/s")

        base2_angles:   List[float] = []
        base2_ang_vels: List[float] = []
        cur_angle = 0.0
        for i in range(len(wz_rad_s)):
            w = wz_rad_s[i]
            for _ in range(substeps_per_seg):
                cur_angle += w * self.frame_dt
                base2_angles.append(cur_angle)
                base2_ang_vels.append(w)
        self._base2_angles   = base2_angles
        self._base2_ang_vels = base2_ang_vels
        self._num_frames     = max(1, len(self._base2_angles))
        self._step_counter   = 0

        record_cfg    = CONFIG.get("record") or task_cfg.get("record", {})
        record_dim    = list(record_cfg.get("dim", ["x", "y", "z"]))
        channels      = resolve_channels(record_dim)
        record_fps    = float(record_cfg.get("fps", 30))
        record_assets = record_cfg.get("assets", ["markers"])

        self.recording_enabled  = (
            "markers" in record_assets and not CONFIG.get("no_record", False)
        )
        self.record_output_path = CONFIG["output"]

        total_angle_deg = math.degrees(base2_angles[-1]) if base2_angles else 0.0
        print("=" * 60)
        print(f"  Config     : {_resolve_path(file_path)}")
        print(f"  Task       : {task}  (torsion, twist around Z)")
        print(f"  Material   : {material}  (foam_mat={foam_mat_name})")
        print(f"  foam E={foam_young:.0f} Pa  ν={foam_poisson}  ρ={foam_density} kg/m³")
        print(f"  MPM        : voxel={voxel_size:.4f} m  "
              f"particles={n_total}  substeps={self.sim_substeps}")
        print(f"  Total twist: {total_angle_deg:+.2f}°  ({self._num_frames} steps)")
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
                pos   = wp.vec3(0.41, -0.20, 0.13),
                pitch = -15.0,
                yaw   = 90.0,
            )
        self.viewer.show_particles = True
        self.particle_colors = wp.full(
            shape  = self.model.particle_count,
            value  = wp.vec3(0.2, 0.45, 0.8),
            device = self.model.device,
        )

        self.capture()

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

    def step(self) -> None:
        target_angle: Optional[float] = (
            self._base2_angles[self._step_counter]
            if self._step_counter < len(self._base2_angles) else None
        )

        if target_angle is not None:
            ang_vel = self._base2_ang_vels[self._step_counter]

            wp.launch(
                kernel = apply_twist,
                dim    = self._base2_indices.shape[0],
                inputs = [
                    self._base2_indices,
                    self._base2_init_pos,
                    self._base2_center,
                    self.state_0.particle_q,
                    self.state_0.particle_qd,
                    self.state_0.mpm.particle_qd_grad,
                    float(target_angle),
                    float(ang_vel),
                ],
                device = self.model.device,
            )

        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        if target_angle is not None:
            half = float(target_angle) / 2.0
            bq = self.state_0.body_q.numpy()
            bq[self._base2_body_idx][0:3] = self._base2_initial_pos
            bq[self._base2_body_idx][3]   = 0.0
            bq[self._base2_body_idx][4]   = 0.0
            bq[self._base2_body_idx][5]   = math.sin(half)
            bq[self._base2_body_idx][6]   = math.cos(half)
            self.state_0.body_q.assign(bq)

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
                cur_deg = (
                    math.degrees(self._base2_angles[self._step_counter - 1])
                    if self._step_counter <= len(self._base2_angles) else 0.0
                )
                print(f"  {100.0 * self._step_counter / self._num_frames:5.1f}%  "
                      f"frame {self._step_counter:>6}/{self._num_frames}  "
                      f"angle={cur_deg:+.2f}°  "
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
