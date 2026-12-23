
import json
import math
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List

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
trial = "2"

CONFIG = {
    "json": "../../../metadata/textile/textile stretching.json",
    "output": f"../../../results/newton/textile stretching/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/textile/textile stretching/json/{data_material}/{trial}.json",
    "mjcf_dir": "../../../assets/mjcf",

    "task": task,
    "material":   material,
    "trial":      trial,
    "physics_dt": 1.0 / 180,
    "no_record":  False,

    "cloth_iterations": 10,

    "marker_match_tol": 1e-2,

    "self_contact_radius": 0.002,
    "self_contact_margin": 0.0035,
    "bvh_rebuild_frames": 10,
}


_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(path, *, base_dir: Path = _SCRIPT_DIR) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p).resolve()


wp.init()


M_TO_MM = 1000.0


DIM_TO_CHANNELS = {
    "translation":      ["x", "y", "z"],
    "orientation":      ["roll", "pitch", "yaw"],
    "linear_velocity":  ["vx", "vy", "vz"],
    "angular_velocity": ["wx", "wy", "wz"],
    "x": ["x"], "y": ["y"], "z": ["z"],
    "roll": ["roll"], "pitch": ["pitch"], "yaw": ["yaw"],
    "vx": ["vx"], "vy": ["vy"], "vz": ["vz"],
    "wx": ["wx"], "wy": ["wy"], "wz": ["wz"],
}

CHANNEL_TO_DIM = {
    "x": "translation", "y": "translation", "z": "translation",
    "roll": "orientation", "pitch": "orientation", "yaw": "orientation",
    "vx": "linear_velocity", "vy": "linear_velocity", "vz": "linear_velocity",
    "wx": "angular_velocity", "wy": "angular_velocity", "wz": "angular_velocity",
}


def _euler_to_quat(euler_deg):
    rx, ry, rz = [math.radians(a) for a in euler_deg]
    qx = wp.quat_from_axis_angle(wp.vec3(1., 0., 0.), rx)
    qy = wp.quat_from_axis_angle(wp.vec3(0., 1., 0.), ry)
    qz = wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), rz)
    return wp.mul(wp.mul(qz, qy), qx)


def _quat_xyzw_to_euler_deg(qx, qy, qz, qw):
    roll  = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx))))
    yaw   = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _load_json_config(path):
    resolved = _resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"[config] Configuration file not found: {resolved} (original path: {path})")
    with open(resolved, 'r', encoding='utf-8') as f:
        return json.load(f)


def resolve_channels(dim_list):
    seen = set()
    channels = []
    for d in dim_list:
        for ch in DIM_TO_CHANNELS.get(d, []):
            if ch not in seen:
                seen.add(ch)
                channels.append(ch)
    if not channels:
        raise ValueError(
            f"record.dim {dim_list!r} no valid channels after parsing.\n"
            f"Supported dimension names: translation/orientation/linear_velocity/angular_velocity "
            f"or channel names: x/y/z/roll/pitch/yaw/vx/vy/vz/wx/wy/wz"
        )
    return channels


def _resolve_material(json_data, asset_name, requested_material):
    mats = json_data['assets'][asset_name]['material']
    if requested_material in mats:
        return requested_material
    return next(iter(mats))


def _mjcf_has_joint(mjcf_path):
    try:
        tree = ET.parse(mjcf_path)
        return tree.getroot().find('.//joint') is not None
    except Exception as ex:
        print(f"[MJCF] Warning: failed to parse '{mjcf_path}' ({ex}); treating it as a regular rigid body.")
        return False


def _add_rigid_entity(builder, model_file, pos, euler, fixed, density, friction):
    body_start = builder.body_count
    honor_mjcf_base = _mjcf_has_joint(model_file)
    builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(
        density=density,
        mu=friction,
    )
    builder.add_mjcf(
        model_file,
        xform    = wp.transform(wp.vec3(*pos), _euler_to_quat(euler)),
        floating = None if honor_mjcf_base else (not fixed),
    )
    body_end = builder.body_count
    return body_start, body_end


def _mjcf_path(model_file: str) -> str:
    stem = Path(model_file).stem
    return f"{CONFIG['mjcf_dir']}/{stem}.xml"


def _make_newton_mesh(vertices, indices):
    verts = [wp.vec3(*v) for v in vertices]
    inds = [int(i) for i in indices]
    errors = []
    for factory in (
        lambda: newton.Mesh(vertices=verts, indices=inds),
        lambda: newton.Mesh(points=verts, indices=inds),
        lambda: newton.Mesh(verts, inds),
    ):
        try:
            return factory()
        except Exception as exc:
            errors.append(repr(exc))
    raise RuntimeError("cannot create newton.Mesh; all attempted signatures failed:\n" + "\n".join(errors))


def _add_mesh_shape_compat(builder, body, mesh, cfg):
    errors = []
    calls = (
        lambda: builder.add_shape_mesh(body, mesh=mesh, cfg=cfg),
        lambda: builder.add_shape_mesh(body=body, mesh=mesh, cfg=cfg),
        lambda: builder.add_shape_mesh(body, mesh, cfg=cfg),
        lambda: builder.add_shape_mesh(body, mesh),
    )
    for call in calls:
        try:
            return call()
        except Exception as exc:
            errors.append(repr(exc))
    raise RuntimeError("add_shape_mesh call failed; all attempted signatures failed:\n" + "\n".join(errors))


def _add_capsule_shape_compat(builder, body, xform, radius, half_height, cfg):
    errors = []
    calls = (
        lambda: builder.add_shape_capsule(body, xform=xform, radius=radius, half_height=half_height, cfg=cfg),
        lambda: builder.add_shape_capsule(body=body, xform=xform, radius=radius, half_height=half_height, cfg=cfg),
        lambda: builder.add_shape_capsule(body, xform, radius, half_height, cfg=cfg),
        lambda: builder.add_shape_capsule(body, radius=radius, half_height=half_height, cfg=cfg),
    )
    for call in calls:
        try:
            return call()
        except Exception as exc:
            errors.append(repr(exc))
    raise RuntimeError("add_shape_capsule call failed; all attempted signatures failed:\n" + "\n".join(errors))


def _fit_capsule_to_vertices(vertices):
    verts = np.asarray(vertices, dtype=float)
    vmin = verts.min(axis=0)
    vmax = verts.max(axis=0)
    center = 0.5 * (vmin + vmax)
    extents = vmax - vmin
    axis = int(np.argmax(extents))
    half_len = 0.5 * float(extents[axis])
    transverse = [0, 1, 2]
    transverse.remove(axis)
    radius = 0.5 * float(max(extents[transverse[0]], extents[transverse[1]]))
    radius = max(radius, 1.0e-5)

    half_height = max(half_len - radius, radius * 0.05)

    if axis == 0:
        q = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.pi * 0.5)
        axis_name = "x"
    elif axis == 1:
        q = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -math.pi * 0.5)
        axis_name = "y"
    else:
        q = wp.quat_identity()
        axis_name = "z"

    return (
        wp.transform(wp.vec3(*center.tolist()), q),
        radius,
        half_height,
        axis_name,
        extents,
    )


def _disable_particle_collision_for_shape_range(model, start, end):
    if end <= start or model.shape_flags is None:
        return
    candidate_names = (
        "COLLIDE_PARTICLES",
        "COLLIDE_PARTICLE",
        "PARTICLE_COLLISION",
        "PARTICLE_CONTACT",
    )
    bit = None
    for name in candidate_names:
        if hasattr(newton.ShapeFlags, name):
            bit = int(getattr(newton.ShapeFlags, name))
            break
    if bit is None:
        print("[collision] warning: the current Newton version has no particle-collision ShapeFlag;"
              "frame may still participate in cloth contact.temporarily remove the frame for validation.")
        return
    flags = model.shape_flags.numpy()
    for shape_id in range(start, end):
        flags[shape_id] &= ~bit
    model.shape_flags.assign(flags)
    print(f"[collision] disabled particle collision for shapes [{start}, {end})")


def load_obj(path):
    vertices: List[List[float]] = []
    tri_indices: List[int] = []
    resolved = _resolve_path(path)
    with open(resolved, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            tag = parts[0]
            if tag == 'v':
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif tag == 'f':
                idx = []
                for tok in parts[1:]:
                    vi = int(tok.split('/')[0])
                    idx.append(vi - 1 if vi > 0 else len(vertices) + vi)
                for k in range(1, len(idx) - 1):
                    tri_indices.extend([idx[0], idx[k], idx[k + 1]])
    return vertices, tri_indices


def _euler_deg_to_rotmat(euler_deg):
    rx, ry, rz = (math.radians(a) for a in euler_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def transform_vertices_to_world(vertices, pos, euler_deg):
    R = _euler_deg_to_rotmat(euler_deg)
    p = np.asarray(pos, dtype=float)
    v = np.asarray(vertices, dtype=float)
    return (v @ R.T) + p[None, :]


def get_mesh_all_edges(world_vertices, tol=1e-3):
    particles = np.asarray(world_vertices, dtype=float)
    x, y, z = particles[:, 0], particles[:, 1], particles[:, 2]
    x_min, x_max = x.min(), x.max()
    y_min, y_max = y.min(), y.max()
    z_min, z_max = z.min(), z.max()
    return {
        "x_low":  np.where(np.abs(x - x_min) < tol)[0].tolist(),
        "x_high": np.where(np.abs(x - x_max) < tol)[0].tolist(),
        "y_low":  np.where(np.abs(y - y_min) < tol)[0].tolist(),
        "y_high": np.where(np.abs(y - y_max) < tol)[0].tolist(),
        "z_low":  np.where(np.abs(z - z_min) < tol)[0].tolist(),
        "z_high": np.where(np.abs(z - z_max) < tol)[0].tolist(),
    }


def _average_edge_length(vertices, tri_indices):
    lengths = []
    for k in range(0, len(tri_indices), 3):
        a, b, c = tri_indices[k], tri_indices[k + 1], tri_indices[k + 2]
        for i, j in ((a, b), (b, c), (c, a)):
            lengths.append(np.linalg.norm(vertices[i] - vertices[j]))
    return float(np.mean(lengths)) if lengths else 0.01


def get_marker_indices(world_vertices, marker_positions, tol=1e-2):
    particles = np.asarray(world_vertices, dtype=float)
    targets = np.asarray(marker_positions, dtype=float)
    indices: List[int] = []
    distances: List[float] = []
    for i, target in enumerate(targets):
        d = np.linalg.norm(particles - target[None, :], axis=1)
        idx = int(np.argmin(d))
        dist = float(d[idx])
        if dist > tol:
            print(f"[Marker] warning: marker {i:02d} nearest vertex is "
                  f"{dist * 1000:.2f} mm away (tol={tol * 1000:.2f} mm)")
        indices.append(idx)
        distances.append(dist)
    if len(set(indices)) != len(indices):
        print("[Marker] warning: multiple markers matched the same vertices")
    print(f"[Marker] matched {len(indices)} markers to cloth vertices (tol={tol * 1000:.2f} mm)")
    return indices, distances


def _pin_particles(model, indices):
    flags = model.particle_flags.numpy()
    active_bit = int(newton.ParticleFlags.ACTIVE)
    for idx in indices:
        flags[idx] &= ~active_bit
    model.particle_flags.assign(flags)


class TrajectoryRecorder:
    def __init__(self, asset_body_index, channels, fps, sim_dt):
        self.asset_body_index = dict(asset_body_index)
        self.channels = channels
        self.fps = fps
        self._step_interval = max(1, round(1.0 / (fps * sim_dt)))
        self._need = {CHANNEL_TO_DIM[ch] for ch in channels if ch in CHANNEL_TO_DIM}
        self._buf = {
            asset_key: {ch: [] for ch in channels}
            for asset_key in self.asset_body_index
        }
        self._step = 0

    def _sample(self, state):
        body_q  = state.body_q.numpy()  if state.body_q  is not None else None
        body_qd = state.body_qd.numpy() if state.body_qd is not None else None
        for asset_key, body_idx in self.asset_body_index.items():
            buf = self._buf[asset_key]
            if "translation" in self._need and body_q is not None:
                px, py, pz = body_q[body_idx][0:3]
                for ch, v in zip(("x", "y", "z"), (px * M_TO_MM, py * M_TO_MM, pz * M_TO_MM)):
                    if ch in buf:
                        buf[ch].append(round(float(v), 6))
            if "orientation" in self._need and body_q is not None:
                qx, qy, qz, qw = body_q[body_idx][3:7]
                roll, pitch, yaw = _quat_xyzw_to_euler_deg(float(qx), float(qy), float(qz), float(qw))
                for ch, v in zip(("roll", "pitch", "yaw"), (roll, pitch, yaw)):
                    if ch in buf:
                        buf[ch].append(round(float(v), 6))
            if "linear_velocity" in self._need and body_qd is not None:
                vx, vy, vz = body_qd[body_idx][0:3]
                for ch, v in zip(("vx", "vy", "vz"), (vx, vy, vz)):
                    if ch in buf:
                        buf[ch].append(round(float(v), 6))
            if "angular_velocity" in self._need and body_qd is not None:
                wx, wy, wz = body_qd[body_idx][3:6]
                for ch, v in zip(("wx", "wy", "wz"),
                                  (math.degrees(wx), math.degrees(wy), math.degrees(wz))):
                    if ch in buf:
                        buf[ch].append(round(float(v), 6))

    def record_initial(self, state):
        self._sample(state)

    def record_step(self, state):
        self._step += 1
        if self._step % self._step_interval != 0:
            return
        self._sample(state)

    def to_dict(self):
        out = {"translation unit": "mm"}
        if "orientation" in self._need:
            out["orientation unit"] = "degrees"
        if "linear_velocity" in self._need or "angular_velocity" in self._need:
            out["velocity unit"] = "m/s"
        out["fps"] = self.fps
        out["channels"] = self.channels
        out.update(self._buf)
        return out

    def save(self, path):
        resolved = _resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"\n[Recorder] Saved -> {resolved}")


class MarkerRecorder:

    def __init__(self, particle_indices, match_distances, channels, fps, sim_dt):
        self.particle_indices = list(particle_indices)
        self.match_distances = list(match_distances)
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
        pts_mm = particle_q[self.particle_indices] * M_TO_MM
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
        print(f"\n[MarkerRecorder] Saved -> {resolved}")
        print(f"  {len(self.marker_names)} markers x {n_frames} samples, channels={self.channels}")


class Example:

    def __init__(self, viewer):
        self.viewer = viewer

        self.frame_dt     = CONFIG["physics_dt"]
        self.fps           = round(1.0 / self.frame_dt)


        self.sim_substeps  = 10
        self.dt            = self.frame_dt / self.sim_substeps
        self.sim_time      = 0.0

        file_path = _resolve_path(CONFIG["json"])
        task      = CONFIG["task"]
        material  = CONFIG["material"]


        json_data = _load_json_config(file_path)
        task_cfg  = json_data['tasks'][task]


        builder = newton.ModelBuilder()


        rod_mat_name = _resolve_material(json_data, 'rod', material)
        rod_mat_cfg  = json_data['assets']['rod']['material'][rod_mat_name]
        rod_model    = json_data['assets']['rod']['model']

        self._rod_initial_pos = np.array(task_cfg['translation']['rod'], dtype=float)
        self._rod_previous_pos = self._rod_initial_pos.copy()
        self._rod_initial_quat = _euler_to_quat(task_cfg['orientation']['rod'])

        rod_shape_start = builder.shape_count
        rod_start, rod_end = _add_rigid_entity(
            builder,
            model_file=str(_resolve_path(_mjcf_path(rod_model))),
            pos=task_cfg['translation']['rod'],
            euler=task_cfg['orientation']['rod'],

            fixed=False,
            density=1000.0,
            friction=float(rod_mat_cfg['friction']),
        )
        rod_shape_end = builder.shape_count

        if rod_end <= rod_start:
            raise RuntimeError("add_mjcf did not create any rod create any body")


        self._rod_body_idx = rod_start
        self._rod_body_range = (rod_start, rod_end)
        self._rod_shape_indices = list(range(rod_shape_start, rod_shape_end))

        print(
            f"[rod collider] add_mjcf: body_range=[{rod_start}, {rod_end}), "
            f"driven_root={self._rod_body_idx}, shapes={self._rod_shape_indices}"
        )


        textile_mat_name = _resolve_material(json_data, 'textile', material)
        textile_mat_cfg  = json_data['assets']['textile']['material'][textile_mat_name]
        textile_model    = json_data['assets']['textile']['model']
        textile_pos      = task_cfg['translation']['textile']
        textile_euler    = task_cfg['orientation']['textile']

        local_vertices, tri_indices = load_obj(_resolve_path(textile_model, base_dir=file_path.parent))
        world_vertices = transform_vertices_to_world(local_vertices, textile_pos, textile_euler)

        density = float(textile_mat_cfg['density'])
        friction = float(textile_mat_cfg['friction'])


        tri_kd = 1.0e-2
        edge_kd = 1.0e-1


        avg_edge = _average_edge_length(np.asarray(world_vertices), tri_indices)
        particle_radius = avg_edge * 0.4


        _K_s   = float(textile_mat_cfg["stretch stiffness"])
        _K_sh  = float(textile_mat_cfg["shear stiffness"])
        _k_th  = float(textile_mat_cfg["bend stiffness"])
        _t_cl  = float(textile_mat_cfg["thickness"])
        if _K_s <= 0.0 or _k_th <= 0.0 or _t_cl <= 0.0:
            raise ValueError(
                f"textile material stiffness/thickness must be positive: K_s={_K_s}, bend={_k_th}, t={_t_cl}"
            )


        _ratio = (_K_s / _K_sh) if _K_sh > 0.0 else float("inf")
        if 2.0 < _ratio < 4.0:
            _K_sh_use, _adj = _K_sh, "in-range(using actual K_sh)"
        else:
            _K_sh_use, _adj = _K_s / 2.7, "clamped(K_sh:=K_s/2.7, ratio->2.7)"
        _avg_edge_cloth = _average_edge_length(np.asarray(world_vertices), tri_indices)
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
            pos      = wp.vec3(0.0, 0.0, 0.0),
            rot      = wp.quat_identity(),
            scale    = 1.0,
            vel      = wp.vec3(0.0, 0.0, 0.0),
            vertices = [wp.vec3(*v) for v in world_vertices],
            indices  = tri_indices,
            density  = density,
            tri_ke   = tri_ke,
            tri_ka   = tri_ka,
            tri_kd   = tri_kd,
            edge_ke  = edge_ke,
            edge_kd  = edge_kd,
            particle_radius = particle_radius,
        )
        builder.color()


        edge_info = get_mesh_all_edges(world_vertices)
        pin_indices = sorted(set(
            edge_info['y_low'] + edge_info['y_high'] +
            edge_info['z_low'] + edge_info['z_high']
        ))

        marker_positions = json_data['markers']['translation']
        marker_indices, marker_distances = get_marker_indices(
            world_vertices, marker_positions, tol=CONFIG['marker_match_tol'])

        self.model = builder.finalize()
        _pin_particles(self.model, pin_indices)


        self.model.soft_contact_ke = 1.0e3
        self.model.soft_contact_kd = 5.0e1
        self.model.soft_contact_mu = 0.0


        shape_ke = self.model.shape_material_ke.numpy()
        shape_kd = self.model.shape_material_kd.numpy()
        shape_mu = self.model.shape_material_mu.numpy()
        for shape_id in self._rod_shape_indices:
            shape_ke[shape_id] = 1.0e3
            shape_kd[shape_id] = 5.0e1
            shape_mu[shape_id] = 0.0
        self.model.shape_material_ke.assign(shape_ke)
        self.model.shape_material_kd.assign(shape_kd)
        self.model.shape_material_mu.assign(shape_mu)


        if hasattr(self.model, "body_inv_mass") and self.model.body_inv_mass is not None:
            body_inv_mass = self.model.body_inv_mass.numpy()
            body_inv_mass[self._rod_body_idx] = 0.0
            self.model.body_inv_mass.assign(body_inv_mass)

        if hasattr(self.model, "body_inv_inertia") and self.model.body_inv_inertia is not None:
            body_inv_inertia = self.model.body_inv_inertia.numpy()
            body_inv_inertia[self._rod_body_idx] = 0.0
            self.model.body_inv_inertia.assign(body_inv_inertia)


        self.solver = newton.solvers.SolverVBD(
            self.model,
            iterations = CONFIG['cloth_iterations'],
            rigid_body_particle_contact_buffer_size = 4096,
            particle_enable_self_contact = True,
            particle_self_contact_radius = float(CONFIG["self_contact_radius"]),
            particle_self_contact_margin = float(CONFIG["self_contact_margin"]),
        )

        self.state_0  = self.model.state()
        self.state_1  = self.model.state()
        self.control  = self.model.control()


        self.soft_contact_margin = max(particle_radius * 2.0, avg_edge * 1.0)
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase="nxn",
            soft_contact_margin=self.soft_contact_margin,
        )
        self.contacts = self.collision_pipeline.contacts()
        print(f"[contact] rod shapes={self._rod_shape_indices}, "
              f"soft_contact_margin={self.soft_contact_margin:.6g} m, "
              f"ke={self.model.soft_contact_ke:g}, kd={self.model.soft_contact_kd:g}")

        newton.eval_fk(
            self.model,
            self.model.joint_q,
            self.model.joint_qd,
            self.state_0,
        )


        driving_path = _resolve_path(CONFIG["driving_data"])
        with open(driving_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        x, y, z = data['rod']['x'], data['rod']['y'], data['rod']['z']
        data_fps = data['FPS']
        substeps_per_seg = max(1, round(self.fps / data_fps))
        vx = [(x[m] - x[m - 1]) / 1000.0 * data_fps for m in range(1, len(x))]
        vy = [(y[m] - y[m - 1]) / 1000.0 * data_fps for m in range(1, len(y))]
        vz = [(z[m] - z[m - 1]) / 1000.0 * data_fps for m in range(1, len(z))]

        rod_positions = []
        cur = self._rod_initial_pos.copy()
        for i in range(len(vx)):
            v = np.array([vx[i], vy[i], vz[i]], dtype=float)
            for _ in range(substeps_per_seg):


                cur = cur + v * self.frame_dt
                rod_positions.append(cur.copy())
        self._rod_positions = rod_positions
        self._num_frames = max(1, len(self._rod_positions))
        self._step_counter = 0


        if self._rod_positions:
            trajectory = np.vstack([
                self._rod_initial_pos[None, :],
                np.asarray(self._rod_positions, dtype=float),
            ])
            frame_jumps = np.linalg.norm(np.diff(trajectory, axis=0), axis=1)
            max_frame_jump = float(frame_jumps.max()) if len(frame_jumps) else 0.0
        else:
            max_frame_jump = 0.0

        max_rod_substep = max(self.soft_contact_margin * 0.25, 1.0e-6)
        required_substeps = max(
            48,
            int(math.ceil(max_frame_jump / max_rod_substep)) if max_frame_jump > 0.0 else 48,
        )

        self.sim_substeps = min(required_substeps, 256)
        self.dt = self.frame_dt / self.sim_substeps
        if required_substeps > 256:
            print(
                f"[trajectory] warning: required_substeps={required_substeps} exceeds cap=256; "
                "trajectory may still tunnel."
            )
        print(
            f"[trajectory] max frame jump={max_frame_jump*1000:.4f} mm, "
            f"max substep target={max_rod_substep*1000:.4f} mm, "
            f"sim_substeps={self.sim_substeps}, dt={self.dt:.8g} s"
        )


        record_cfg = CONFIG.get('record') or task_cfg.get('record', {})
        record_dim = list(record_cfg.get('dim', ['x', 'y', 'z']))
        channels   = resolve_channels(record_dim)
        record_fps = float(record_cfg.get('fps', 30))
        record_assets = record_cfg.get('assets', ['markers'])

        self.recording_enabled  = ('markers' in record_assets) and not CONFIG.get('no_record', False)
        self.record_output_path = CONFIG["output"]

        print("=" * 60)
        print(f"  Config    : {file_path}")
        print(f"  Task      : {task}")
        print(f"  Material  : {material} (textile={textile_mat_name})")
        print(f"  Markers   : {len(marker_positions)} @ {record_fps} Hz"
              f"{'  [disabled]' if not self.recording_enabled else ''}")
        print(f"  dim       : {record_dim}  ->  channels: {channels}")
        print(f"  Frames    : {self._num_frames}  (fps={self.fps}, dt={self.dt:.5f}s)")
        print(f"  Frame     : disabled; cloth boundary fixed by inactive particles")
        print(f"  Rod       : kinematic add_mjcf body, body_idx={self._rod_body_idx}")
        print(f"  Contact   : rod-cloth CollisionPipeline + cloth self-contact, margin={self.soft_contact_margin*1000:.3f} mm")
        print(f"  Output    : {_resolve_path(self.record_output_path)}")
        print("=" * 60)

        self.recorder = MarkerRecorder(marker_indices, marker_distances, channels, record_fps, self.dt)
        if self.recording_enabled:
            self.recorder.record_initial(self.state_0)

        self._frame_counter = 0
        self._bvh_rebuild_frames = max(1, int(CONFIG["bvh_rebuild_frames"]))
        self._t0 = time.perf_counter()
        self._saved = False

        self.viewer.set_model(self.model)
        self._setup_camera()

    def _setup_camera(self):
        if not hasattr(self.viewer, "set_camera"):
            return
        dist = 1.2
        inv_sqrt3 = 1.0 / math.sqrt(3.0)
        cam_pos = wp.vec3(dist * inv_sqrt3, dist * inv_sqrt3, dist * inv_sqrt3)
        dx = dy = dz = -inv_sqrt3
        pitch = math.degrees(math.asin(dz))
        yaw   = math.degrees(math.atan2(dy, dx))
        self.viewer.set_camera(cam_pos, pitch, yaw)


    def step(self):

        if self._step_counter < len(self._rod_positions):
            target_pos = np.asarray(
                self._rod_positions[self._step_counter],
                dtype=float,
            )
        else:
            target_pos = None

        if target_pos is not None:
            start_pos = self._rod_previous_pos.copy()
            rod_velocity = (target_pos - start_pos) / self.frame_dt
        else:
            start_pos = None
            rod_velocity = None


        for substep_idx in range(self.sim_substeps):
            if target_pos is not None:
                alpha = float(substep_idx + 1) / float(self.sim_substeps)
                substep_pos = start_pos + alpha * (target_pos - start_pos)


                quat_xyzw = np.array([
                    float(self._rod_initial_quat[0]),
                    float(self._rod_initial_quat[1]),
                    float(self._rod_initial_quat[2]),
                    float(self._rod_initial_quat[3]),
                ], dtype=float)

                for _st in (self.state_0, self.state_1):
                    body_q = _st.body_q.numpy()
                    body_q[self._rod_body_idx][0:3] = substep_pos
                    body_q[self._rod_body_idx][3:7] = quat_xyzw
                    _st.body_q.assign(body_q)

                    body_qd = _st.body_qd.numpy()
                    body_qd[self._rod_body_idx][0:3] = rod_velocity
                    body_qd[self._rod_body_idx][3:6] = 0.0
                    _st.body_qd.assign(body_qd)

            self.state_0.clear_forces()


            self.collision_pipeline.collide(self.state_0, self.contacts)


            if (
                substep_idx == 0
                and self._frame_counter % self._bvh_rebuild_frames == 0
            ):
                self.solver.rebuild_bvh(self.state_0)

            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

            if self.recording_enabled:
                self.recorder.record_step(self.state_0)

        if target_pos is not None:
            self._rod_previous_pos = target_pos.copy()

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
                ) * (self._num_frames - self._frame_counter)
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

    def render(self):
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
