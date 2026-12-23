
import json
import math
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import warp as wp
import newton
import newton.examples
import newton.solvers
task = "default"
material = "soft"
trial = "1"

CONFIG = {
    "json": "../../../metadata/rigid/bouncing ball.json",
    "output": f"../../../results/newton/bouncing ball/{material}/{task}/{trial}.json",
    "mjcf_dir": "../../../assets/mjcf",

    "task": task,
    "material":   material,
    "trial":      trial,
    "duration":   4,

    "physics_dt": 1.0 / 180.0,
    "no_record":  False,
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


def _mjcf_has_joint(mjcf_path):
    try:
        tree = ET.parse(mjcf_path)
        return tree.getroot().find('.//joint') is not None
    except Exception as ex:
        print(f"[MJCF] Warning: failed to parse '{mjcf_path}' ({ex}); treating it as a regular rigid body.")
        return False


def _add_entity(builder, model_file, pos, euler, fixed, density, friction):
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


def _mjcf_path(asset_name: str) -> str:
    name_map = {
        "ball": "ball-6",
    }
    filename = name_map.get(asset_name, asset_name)
    return f"{CONFIG['mjcf_dir']}/{filename}.xml"


def _resolve_material(json_data, asset_name, requested_material):
    mats = json_data['assets'][asset_name]['material']
    if requested_material in mats:
        return requested_material
    return next(iter(mats))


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
                for ch, v in zip(("x", "y", "z"),
                                  (px * M_TO_MM, py * M_TO_MM, pz * M_TO_MM)):
                    if ch in buf:
                        buf[ch].append(round(float(v), 6))

            if "orientation" in self._need and body_q is not None:
                qx, qy, qz, qw = body_q[body_idx][3:7]
                roll, pitch, yaw = _quat_xyzw_to_euler_deg(
                    float(qx), float(qy), float(qz), float(qw))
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
        tmp = resolved.with_suffix(resolved.suffix + ".tmp")
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        os.replace(tmp, resolved)
        print(f"\n[Recorder] Saved -> {resolved}")
        for name, ch_buf in self._buf.items():
            n = len(next(iter(ch_buf.values()), []))
            print(f"  {name}: {n} samples  channels={list(ch_buf.keys())}")


def _resolve_asset_body_index(asset_body_ranges, requested_assets, body_remap=None):
    body_remap = body_remap or {}
    mapping = {}
    for key in requested_assets:
        rng = asset_body_ranges.get(key)
        if not rng or rng[1] <= rng[0]:
            print(f"[record] No rigid body was found for asset '{key}'; skipping it in the recording.")
            continue
        old_idx = rng[1] - 1
        mapping[key] = body_remap.get(old_idx, old_idx)
    return mapping


class Example:

    def __init__(self, viewer):
        self.viewer = viewer


        self.frame_dt     = CONFIG["physics_dt"]
        self.fps          = round(1.0 / self.frame_dt)
        self.sim_substeps = 1
        self.dt           = self.frame_dt / self.sim_substeps
        self.sim_time     = 0.0


        file_path = CONFIG["json"]
        task      = CONFIG["task"]
        material  = CONFIG["material"]

        json_data = _load_json_config(file_path)
        task_cfg  = json_data['tasks'][task]


        asset_names = list(task_cfg['assets'])
        asset_order = tuple(asset_names)

        fixed_map     = task_cfg.get('fixed', {})
        kinematic_map = task_cfg.get('kinematic', {})


        builder = newton.ModelBuilder()
        builder.add_ground_plane(height = json_data['tasks'][task]['translation']['ground'][2])

        resolved_mats = {}
        restitutions  = []
        asset_body_ranges = {}

        for name in asset_names:
            mat = _resolve_material(json_data, name, material)
            resolved_mats[name] = mat
            asset_mat_cfg = json_data['assets'][name]['material'][mat]
            restitutions.append(asset_mat_cfg['restitution'])


            body_start, body_end = _add_entity(
                builder,
                model_file = str(_resolve_path(_mjcf_path(name))),
                pos        = task_cfg['translation'][name],
                euler      = task_cfg['orientation'][name],
                fixed      = fixed_map.get(name, False),
                density    = asset_mat_cfg['density'],
                friction   = asset_mat_cfg['friction'],
            )
            asset_body_ranges[name] = (body_start, body_end)

        self.restitution = min(restitutions) if restitutions else 0.0

        self.model = builder.finalize()


        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
        )


        self.state_0  = self.model.state()
        self.state_1  = self.model.state()
        self.control  = self.model.control()
        self.contacts = self.model.contacts()

        newton.eval_fk(
            self.model,
            self.model.joint_q,
            self.model.joint_qd,
            self.state_0,
        )


        self._num_frames    = max(1, int(CONFIG["duration"] / self.frame_dt))
        self._frame_counter = 0
        self._t0            = time.perf_counter()
        self._saved         = False


        record_cfg = CONFIG.get('record') or task_cfg.get('record', {})

        record_dim = list(record_cfg.get('dim', ['translation']))
        channels   = resolve_channels(record_dim)
        record_fps = float(record_cfg.get('fps', 30))

        record_assets = record_cfg.get('assets', list(asset_order)) or list(asset_order)

        dynamic_assets = [
            k for k in asset_order
            if not fixed_map.get(k, False) and not kinematic_map.get(k, False)
        ]

        asset_body_index = _resolve_asset_body_index(asset_body_ranges, record_assets)

        self.recording_enabled  = bool(asset_body_index) and not CONFIG.get('no_record', False)
        self.record_output_path = CONFIG["output"]

        print("=" * 60)
        print(f"  Config    : {_resolve_path(file_path)}")
        print(f"  Task      : {task}")
        print(f"  Material  : {material}  (resolved per-asset: {resolved_mats})")
        print(f"  Assets    : {asset_names}")
        print(f"  Dynamic   : {dynamic_assets}")
        print(f"  Duration  : {CONFIG['duration']}s  frames={self._num_frames}  "
              f"(fps={self.fps}, dt={self.dt:.5f}s)")
        print(f"  Record    : {list(asset_body_index.keys())} @ {record_fps} Hz"
              f"{'  [disabled]' if not self.recording_enabled else ''}")
        print(f"  dim       : {record_dim}  ->  channels: {channels}")
        print(f"  Output    : {_resolve_path(self.record_output_path)}")
        print("=" * 60)

        self.recorder = TrajectoryRecorder(asset_body_index, channels, record_fps, self.dt)
        if self.recording_enabled:
            self.recorder.record_initial(self.state_0)


        axis_len = 1.0
        self._axis_starts = wp.array(
            [(0., 0., 0.), (0., 0., 0.), (0., 0., 0.)], dtype=wp.vec3)
        self._axis_ends = wp.array(
            [(axis_len, 0., 0.), (0., axis_len, 0.), (0., 0., axis_len)], dtype=wp.vec3)
        self._axis_colors = wp.array(
            [(1., 0., 0.), (0., 1., 0.), (0., 0., 1.)], dtype=wp.vec3)

        self.viewer.set_model(self.model)
        self._setup_camera()

    def _setup_camera(self):
        if not hasattr(self.viewer, "set_camera"):
            return
        dist     = 1.5
        inv_sqrt3 = 1.0 / math.sqrt(3.0)
        cam_pos  = wp.vec3(dist * inv_sqrt3, dist * inv_sqrt3, dist * inv_sqrt3)
        dx = dy = dz = -inv_sqrt3
        pitch = math.degrees(math.asin(dz))
        yaw   = math.degrees(math.atan2(dy, dx))
        self.viewer.set_camera(cam_pos, pitch, yaw)


    def step(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.model.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0, self.state_1,
                self.control, self.contacts,
                self.dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0
            if self.recording_enabled:
                self.recorder.record_step(self.state_0)
        self.sim_time += self.frame_dt


        self._frame_counter += 1
        if self._num_frames:
            log_interval = max(1, self._num_frames // 10)
            if self._frame_counter % log_interval == 0 or self._frame_counter == self._num_frames:
                elapsed = time.perf_counter() - self._t0
                eta = (elapsed / max(self._frame_counter, 1)) * (self._num_frames - self._frame_counter)
                print(f"  {100.0 * self._frame_counter / self._num_frames:5.1f}%  "
                      f"frame {self._frame_counter:>6}/{self._num_frames}  "
                      f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")


            if self._frame_counter == self._num_frames and self.recording_enabled and not self._saved:
                self.recorder.save(self.record_output_path)
                self._saved = True

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_lines(
            "world_axes",
            self._axis_starts,
            self._axis_ends,
            self._axis_colors,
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
