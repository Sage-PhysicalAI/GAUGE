
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import warp as wp
import newton
import newton.examples
import newton.solvers


task = "task-1"
material = "wood"
trial = "14"

CONFIG = {
    "json": "../../../metadata/rigid/turntable.json",
    "output": f"../../../results/newton/turntable/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/rigid/turntable/json/{material}/{task}/{trial}.json",
    "mjcf_dir": "../../../assets/mjcf",

    "task": task,
    "material":   material,
    "trial":      trial,
    "duration":   8,
    "physics_dt": 1.0 / 180.0,
    "no_record":  False,

    "trajectory_angle_field": "ez",
    "driven_joint_name":      "plate_rot_joint",
    "drive_target_kp":  0,
    "drive_target_kd":  20,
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


def _add_entity(builder, model_file, pos, euler, fixed, density, friction,
                honor_mjcf_base=False):
    builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(
        density=density,
        mu=friction,
    )
    builder.add_mjcf(
        model_file,
        xform    = wp.transform(wp.vec3(*pos), _euler_to_quat(euler)),
        floating = None if honor_mjcf_base else (not fixed),
    )


def _mjcf_path(asset_name: str) -> str:
    name_map = {

    }
    filename = name_map.get(asset_name, asset_name)
    return f"{CONFIG['mjcf_dir']}/{filename}.xml"


def _resolve_material(json_data, asset_name, requested_material):
    mats = json_data['assets'][asset_name]['material']
    if len(mats) == 1:
        return next(iter(mats.keys()))
    if requested_material not in mats:
        raise KeyError(
            f"[config] material '{requested_material}' is not defined for asset '{asset_name}'. "
            f"Available materials: {list(mats.keys())}"
        )
    return requested_material


def _find_joint_by_name(builder, name, start, stop):
    for j in range(start, stop):
        if builder.joint_label[j].split("/")[-1] == name:
            return j
    for j in range(start, stop):
        if name in builder.joint_label[j]:
            return j
    return -1


def _find_driven_joint(builder, joint_count_before, joint_name_hint=None):
    stop = builder.joint_count
    if joint_name_hint:
        idx = _find_joint_by_name(builder, joint_name_hint, joint_count_before, stop)
        if idx >= 0:
            return idx
    new_joints = list(range(joint_count_before, stop))
    if len(new_joints) == 1:
        return new_joints[0]
    return -1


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


def _resolve_asset_body_index(model, asset_keys, asset_order):
    labels = list(getattr(model, "body_label", []) or [])
    mapping = {}
    for key in asset_keys:
        idx = None
        if key in labels:
            idx = labels.index(key)
        else:
            for j, lbl in enumerate(labels):
                if lbl and key.lower() in lbl.lower():
                    idx = j
                    break
        if idx is None and key in asset_order:
            fallback = asset_order.index(key)
            if fallback < model.body_count:
                idx = fallback
        if idx is not None:
            mapping[key] = idx
        else:
            print(f"[record] No rigid body was found for asset '{key}'; skipping it in the recording.")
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


        body_name = task_cfg['assets'][0]
        base_name = task_cfg['assets'][1]
        asset_order = (body_name, base_name)


        mat_body = _resolve_material(json_data, body_name, material)
        mat_base = _resolve_material(json_data, base_name, material)


        rest_body = json_data['assets'][body_name]['material'][mat_body]['restitution']


        if mat_base == mat_body:
            base_friction    = json_data['assets'][body_name]['material'][mat_body]['friction']
            base_restitution = json_data['assets'][body_name]['material'][mat_body]['restitution']
            print(f"[material] '{base_name}' with '{body_name}' same material ({mat_base}); "
                  f"friction/restitution using '{body_name}' values: "
                  f"f={base_friction:.4f}  r={base_restitution:.4f}")
        else:
            base_friction    = json_data['assets'][base_name]['material'][mat_base]['friction']
            base_restitution = json_data['assets'][base_name]['material'][mat_base]['restitution']

        self.restitution = min(rest_body, base_restitution)

        fixed_map     = task_cfg.get('fixed', {})
        kinematic_map = task_cfg.get('kinematic', {})


        is_driven_base = bool(kinematic_map.get(base_name, False)) and \
            not bool(fixed_map.get(base_name, False))


        builder = newton.ModelBuilder()
        builder.add_ground_plane()

        _add_entity(
            builder,
            model_file = str(_resolve_path(_mjcf_path(body_name))),
            pos        = task_cfg['translation'][body_name][mat_body],
            euler      = task_cfg['orientation'][body_name][mat_body],
            fixed      = fixed_map.get(body_name, False),
            density    = json_data['assets'][body_name]['material'][mat_body]['density'],
            friction   = json_data['assets'][body_name]['material'][mat_body]['friction'],
        )


        joint_count_before = builder.joint_count

        _add_entity(
            builder,
            model_file      = str(_resolve_path(_mjcf_path(base_name))),
            pos             = task_cfg['translation'][base_name][mat_base],
            euler           = task_cfg['orientation'][base_name][mat_base],
            fixed           = fixed_map.get(base_name, False),
            density         = json_data['assets'][base_name]['material'][mat_base]['density'],
            friction        = base_friction,


            honor_mjcf_base = is_driven_base,
        )


        self._driven_joint_idx = None
        if is_driven_base:
            self._driven_joint_idx = _find_driven_joint(
                builder, joint_count_before, CONFIG.get('driven_joint_name'))
            if self._driven_joint_idx < 0:
                added = [builder.joint_label[j] for j in range(joint_count_before, builder.joint_count)]
                print(f"[drive] Warning: No hinge joint to drive was found in the MJCF for '{base_name}'."
                      f" A joint was added ({added}), preserving the joint type from the MJCF for '{base_name}', "
                      f"but will not be actively driven (it will not rotate under gravity and will not follow the target trajectory).")
            else:
                drive_qd_start_in_builder = int(builder.joint_qd_start[self._driven_joint_idx])
                builder.joint_target_mode[drive_qd_start_in_builder] = int(newton.JointTargetMode.POSITION_VELOCITY)
                builder.joint_target_ke[drive_qd_start_in_builder]   = CONFIG["drive_target_kp"]
                builder.joint_target_kd[drive_qd_start_in_builder]   = CONFIG["drive_target_kd"]
                print(f"[drive] '{base_name}' drive joint configured: joint_idx={self._driven_joint_idx}  "
                      f"('{builder.joint_label[self._driven_joint_idx]}')  "
                      f"qd_start={drive_qd_start_in_builder}  "
                      f"kp={CONFIG['drive_target_kp']}  kd={CONFIG['drive_target_kd']}")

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


        self._drive_enabled = False
        self._drive_angle   = 0.0
        self._traj_idx      = 0
        self._vel_seq       = []
        self._repeat        = 1

        if self._driven_joint_idx is not None:
            q_starts  = self.model.joint_q_start.numpy()
            qd_starts = self.model.joint_qd_start.numpy()
            self._drive_q_start  = int(q_starts[self._driven_joint_idx])
            self._drive_qd_start = int(qd_starts[self._driven_joint_idx])
            print(f"[drive] joint_q_start={self._drive_q_start}  joint_qd_start={self._drive_qd_start}")

            trajectory_path = CONFIG.get('driving_data')
            resolved_traj = _resolve_path(trajectory_path)
            angle_field = CONFIG.get('trajectory_angle_field', 'ez')
            if resolved_traj.exists():
                try:
                    with open(resolved_traj, 'r', encoding='utf-8') as f:
                        traj_data = json.load(f)
                    angles   = traj_data[base_name][angle_field]
                    data_fps = float(traj_data['FPS'])


                    self._vel_seq = [
                        math.radians(angles[m] - angles[m - 1]) * data_fps
                        for m in range(1, len(angles))
                    ]
                    if self._vel_seq[0] < 0:
                        self._vel_seq = [-self._vel_seq[m] for m in range(1, len(self._vel_seq))]
                    self._repeat = max(1, int(self.fps / data_fps))
                    self._drive_enabled = True
                    print(f"[drive] Trajectory loaded: {resolved_traj} ({len(self._vel_seq)} segments); "
                          f"data_fps={data_fps}, repeat={self._repeat}; simulation steps per trajectory frame")
                except Exception as ex:
                    print(f"[drive] Warning: failed to load or parse the trajectory file ({ex}); "
                          f"'{base_name}' will keep the initial angle unchanged.")
            else:
                print(f"[drive] Trajectory data file not found: {resolved_traj}; "
                      f"'{base_name}' will keep the initial angle unchanged (the hinge is preserved, but there is no target trajectory to follow).")


        if self._drive_enabled:
            self._num_frames = len(self._vel_seq) * self._repeat
            print(len(self._vel_seq))
        else:
            self._num_frames = max(1, int(CONFIG["duration"] / self.frame_dt))
        self._frame_counter = 0
        self._t0            = time.perf_counter()
        self._saved         = False


        record_cfg = CONFIG.get('record') or task_cfg.get('record', {})

        record_dim = list(record_cfg.get('dim', ['translation']))
        channels   = resolve_channels(record_dim)
        record_fps = float(record_cfg.get('fps', 30))


        dynamic_assets = [
            k for k in asset_order
            if not fixed_map.get(k, False) and not kinematic_map.get(k, False)
        ]

        requested_assets = record_cfg.get(
            'assets', task_cfg.get('assets', list(asset_order))) or list(asset_order)
        record_assets = [a for a in requested_assets if a in dynamic_assets] or dynamic_assets

        asset_body_index = _resolve_asset_body_index(self.model, record_assets, asset_order)

        self.recording_enabled  = bool(asset_body_index) and not CONFIG.get('no_record', False)
        self.record_output_path = CONFIG["output"]

        print("=" * 60)
        print(f"  Config    : {_resolve_path(file_path)}")
        print(f"  Task      : {task}"
              f"{'  (driven turntable)' if is_driven_base else '  (free fall)'}")
        print(f"  Material  : {material}  (body={body_name}:{mat_body}  base={base_name}:{mat_base})")
        print(f"  Duration  : frames={self._num_frames}  (fps={self.fps}, dt={self.dt:.5f}s)")
        if is_driven_base:
            print(f"  Drive     : {'ENABLED' if self._drive_enabled else 'DISABLED (static)'}")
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


    def _apply_joint_velocity(self, v_rad_s):
        self._drive_angle += v_rad_s * self.dt

        q  = self.control.joint_target_q.numpy()
        qd = self.control.joint_target_qd.numpy()


        q[self._drive_qd_start]  = self._drive_angle
        qd[self._drive_qd_start] = v_rad_s
        self.control.joint_target_q.assign(q)
        self.control.joint_target_qd.assign(qd)


    def step(self):
        if self._drive_enabled:
            traj_i  = self._traj_idx // self._repeat
            v_rad_s = self._vel_seq[traj_i] if traj_i < len(self._vel_seq) else 0.0
            self._traj_idx += 1
            self._apply_joint_velocity(v_rad_s)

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


        if self._drive_enabled and self._num_frames:
            log_interval = max(1, self._num_frames // 10)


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


    viewer_name = str(getattr(args, "viewer", "")).lower()
    headless_mode = viewer_name in {"null", "none", "headless"}

    try:
        if headless_mode:
            print(
                f"[Headless] running headlessly for {example._num_frames} frames",
                flush=True,
            )

            for _ in range(example._num_frames):
                example.step()


            wp.synchronize()

            if example._frame_counter != example._num_frames:
                raise RuntimeError(
                    f"Headless simulation did not complete: "
                    f"{example._frame_counter}/{example._num_frames} frames"
                )


            if example.recording_enabled and not example._saved:
                example.recorder.save(example.record_output_path)
                example._saved = True

        else:

            newton.examples.run(example, args)

    finally:

        if (
            example.recording_enabled
            and not example._saved
            and example._frame_counter == example._num_frames
        ):
            example.recorder.save(example.record_output_path)
            example._saved = True

        elif (
            example.recording_enabled
            and example._frame_counter != example._num_frames
        ):
            print(
                f"[warning] Simulation did not finish completely: "
                f"{example._frame_counter}/{example._num_frames} frames; "
                "incomplete results are not saved.",
                flush=True,
            )
