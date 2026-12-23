
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
import genesis as gs


task = "task-2"
material = "metal"
trial = "1"

CONFIG = {
    "json": "../../../metadata/rigid/slope slider.json",
    "output": f"../../../results/genesis/slope slider/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/rigid/slope slider/json/{material}/{task}/{trial}.json",
    "mjcf": "../../../assets/mjcf/board.xml",

    "task": task,
    "material": material,
    "trial": trial,
}


_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(path, *, base_dir: Path = _SCRIPT_DIR) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p).resolve()


gs.init(backend = gs.gpu)


def to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x)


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

M_TO_MM = 1_000.0


def resolve_channels(dim_list: List[str]) -> List[str]:
    seen: Set[str] = set()
    channels: List[str] = []
    for d in dim_list:
        for ch in DIM_TO_CHANNELS.get(d, []):
            if ch not in seen:
                seen.add(ch)
                channels.append(ch)
    if not channels:
        raise ValueError(
            f"record.dim {dim_list!r} resolved to no valid channels. Supported: "
            f"dimension names translation/orientation/linear_velocity/angular_velocity, "
            f"or channel names x/y/z/roll/pitch/yaw/vx/vy/vz/wx/wy/wz directly."
        )
    return channels


def quat_to_euler_deg(q):
    w, x, y, z = (float(v) for v in q)
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


class TrajectoryRecorder:

    def __init__(self, entities: Dict[str, Any], channels: List[str], fps: float, sim_dt: float) -> None:
        self.entities = entities
        self.channels = channels
        self.fps = fps
        self._step_interval = max(1, round(1.0 / (fps * sim_dt)))
        self._need: Set[str] = {CHANNEL_TO_DIM[ch] for ch in channels if ch in CHANNEL_TO_DIM}
        self._buf: Dict[str, Dict[str, List[float]]] = {
            name: {ch: [] for ch in channels} for name in entities
        }
        self._step = 0

    def _sample(self) -> None:
        for name, entity in self.entities.items():
            buf = self._buf[name]

            if "translation" in self._need:
                t = to_numpy(entity.get_pos())
                for ch, v in zip(("x", "y", "z"), (t[0] * M_TO_MM, t[1] * M_TO_MM, t[2] * M_TO_MM)):
                    if ch in buf:
                        buf[ch].append(round(float(v), 6))

            if "orientation" in self._need:
                roll, pitch, yaw = quat_to_euler_deg(to_numpy(entity.get_quat()))
                for ch, v in zip(("roll", "pitch", "yaw"), (roll, pitch, yaw)):
                    if ch in buf:
                        buf[ch].append(round(float(v), 6))

            if "linear_velocity" in self._need:
                v = to_numpy(entity.get_vel())
                for ch, val in zip(("vx", "vy", "vz"), v):
                    if ch in buf:
                        buf[ch].append(round(float(val), 6))

            if "angular_velocity" in self._need:
                w = to_numpy(entity.get_ang())
                for ch, val in zip(("wx", "wy", "wz"), w):
                    if ch in buf:
                        buf[ch].append(round(float(val), 6))

    def record_initial(self) -> None:
        self._sample()

    def record_step(self) -> None:
        self._step += 1
        if self._step % self._step_interval != 0:
            return
        self._sample()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"translation unit": "mm"}
        if "orientation" in self._need:
            out["orientation unit"] = "degrees"
        if "linear_velocity" in self._need or "angular_velocity" in self._need:
            out["velocity unit"] = "m/s"
        out.update(self._buf)
        return out

    def save(self, path: str) -> None:
        resolved = _resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"[Recorder] Saved -> {resolved.as_posix()}")
        for name, ch_buf in self._buf.items():
            n = len(next(iter(ch_buf.values()), []))
            print(f"  {name}: {n} samples  channels={list(ch_buf.keys())}")


def main():
    fps = 180
    file_path = _resolve_path(CONFIG["json"])
    task = CONFIG["task"]
    material = CONFIG["material"]
    with open(file_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)


    rec_cfg = json_data['tasks'][task].get('record', {})
    record_assets = rec_cfg.get('assets', list(json_data['tasks'][task]['assets']))
    record_fps = float(rec_cfg.get('fps', 30))
    record_dim = list(rec_cfg.get('dim', ['translation']))
    channels = resolve_channels(record_dim)

    record_output = CONFIG["output"]

    print(f"[slope slider] task={task}")
    print(f"[slope slider] record: {record_assets} @ {record_fps} Hz, dim={record_dim} -> channels={channels}")
    print(f"[slope slider] output: {_resolve_path(record_output).as_posix()}")

    scene = gs.Scene(
        sim_options = gs.options.SimOptions(
            dt = 1/fps,
            ),
        rigid_options = gs.options.RigidOptions(
            constraint_solver = gs.constraint_solver.Newton,
            ),
        vis_options = gs.options.VisOptions(
            visualize_sph_boundary = True,
            ),
        show_viewer = True,
        show_FPS = False,
        )

    ground = scene.add_entity(
        morph = gs.morphs.Plane(),
        )

    cube = scene.add_entity(
        gs.morphs.Mesh(
            file=_resolve_path(json_data['assets']['cube']['model'], base_dir=file_path.parent).as_posix(),
            pos = tuple(json_data['tasks'][task]['translation']['cube'][material]),
            euler = tuple(json_data['tasks'][task]['orientation']['cube'][material]),
            fixed = json_data['tasks'][task]['fixed']['cube'],
            ),
        material = gs.materials.Rigid(
            friction = json_data['assets']['cube']['material'][material]['friction'],
            needs_coup = True,
            coup_friction = json_data['assets']['cube']['material'][material]['friction'],
            coup_restitution = json_data['assets']['cube']['material'][material]['restitution'],
            ),
        )

    if not json_data['tasks'][task]['kinematic']['board']:
        board = scene.add_entity(
            gs.morphs.Mesh(
                file=_resolve_path(json_data['assets']['board']['model'], base_dir=file_path.parent).as_posix(),
                pos = tuple(json_data['tasks'][task]['translation']['board'][material]),
                euler = tuple(json_data['tasks'][task]['orientation']['board'][material]),
                fixed = json_data['tasks'][task]['fixed']['board'],
                ),
            material = gs.materials.Rigid(
                friction = json_data['assets']['board']['material']["wood"]['friction'],
                needs_coup = False,
                coup_friction = json_data['assets']['board']['material']["wood"]['friction'],
                coup_restitution = json_data['assets']['board']['material']["wood"]['restitution'],
                ),
            )
    else:
        board = scene.add_entity(
            gs.morphs.MJCF(
                file=_resolve_path(CONFIG["mjcf"]).as_posix(),
                pos = tuple(json_data['tasks'][task]['translation']['board'][material]),
                euler = tuple(json_data['tasks'][task]['orientation']['board'][material]),
                ),
            material = gs.materials.Rigid(
                friction = json_data['assets']['board']['material']["wood"]['friction'],
                needs_coup = True,
                coup_friction = json_data['assets']['board']['material']["wood"]['friction'],
                coup_restitution = json_data['assets']['board']['material']["wood"]['restitution'],
                ),
            )


    entities_by_name = {"cube": cube, "board": board}
    fixed_flags = json_data['tasks'][task]['fixed']
    dynamic_entities = {n: e for n, e in entities_by_name.items() if not fixed_flags.get(n, False)}
    record_entities = {n: dynamic_entities[n] for n in record_assets if n in dynamic_entities}
    if not record_entities:
        record_entities = dynamic_entities

    recorder = TrajectoryRecorder(
        entities=record_entities,
        channels=channels,
        fps=record_fps,
        sim_dt=1/fps,
        )

    scene.build()
    cube.set_mass(json_data['assets']['cube']['material'][material]['mass'])
    if not json_data['tasks'][task]['kinematic']['board']:
        board.set_mass(json_data['assets']['board']['material']["wood"]['mass'])
    else:
        board.links[1].set_mass(10000000)

    recorder.record_initial()

    if not json_data['tasks'][task]['kinematic']['board']:
        for i in range(500):
            scene.step()
            recorder.record_step()
    else:
        with open(_resolve_path(CONFIG["driving_data"]), 'r', encoding='utf-8') as f:
            data = json.load(f)
            ey = data['board']['ey']
            data_fps = data['FPS']
            vey = [abs(ey[m]-ey[m-1])*3.1415926535/180*data_fps for m in range(1, len(ey))]
        for i in range(len(vey)):
            for j in range(int(fps/data_fps)):
                board.set_dofs_velocity(vey[i], dofs_idx_local = 0, skip_forward = True)
                scene.step()
                recorder.record_step()

    recorder.save(record_output)


if __name__ == "__main__":
    main()
