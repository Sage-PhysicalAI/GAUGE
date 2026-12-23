from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Set


task = "task-3"
material = "metal"
trial = "1"

CONFIG = {
    "json": "../../../metadata/rigid/slope slider.json",
    "output": f"../../../results/isaacsim/slope slider/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/rigid/slope slider/json/{material}/{task}/{trial}.json",
    "usd": "../../../assets/usd/slope slider.usd",

    "task": task,
    "material":   material,
    "trial":      trial,
    "duration":   2.0,
    "physics_dt": 1.0 / 180.0,

    "drive_damping":  1e8,
    "drive_stiffness": 0.0,
}


_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(path, *, base_dir: Path = _SCRIPT_DIR) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p).resolve()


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


ASSET_PRIM: Dict[str, str] = {
    "cube":        "/World/assets/cube",
    "board":       "/World/assets/board",
    "GroundPlane": "/World/assets/GroundPlane",
}
MATERIAL_PRIM: Dict[str, str] = {
    "wood":    "/World/materials/wood",
    "plastic": "/World/materials/plastic",
    "metal":   "/World/materials/metal",
}
PRIM_SHORT: Dict[str, str] = {v: k for k, v in ASSET_PRIM.items()}

REVOLUTE_JOINT_PATH = "/World/joints/RevoluteJoint"

M_TO_MM = 1_000.0


from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})

import carb
from isaacsim.core.api import World
from isaacsim.core.utils.stage import get_current_stage, open_stage
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade


def euler_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> Gf.Quatd:
    r, p, y = (math.radians(a) for a in (roll_deg, pitch_deg, yaw_deg))
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return Gf.Quatd(
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def quat_to_euler_deg(q: Gf.Quatd):
    w = q.GetReal()
    x, y, z = q.GetImaginary()
    roll  = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw   = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _get_or_add_xform_op(prim: Usd.Prim, op_name: str, op_type: str, precision):
    xf = UsdGeom.Xformable(prim)
    for op in xf.GetOrderedXformOps():
        if op.GetOpName() == op_name:
            return op
    return getattr(xf, f"Add{op_type}Op")(precision)


def _op_precision(prim: Usd.Prim, op_name: str):
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        if op.GetOpName() == op_name:
            return op.GetPrecision()
    return None


def set_translation(prim: Usd.Prim, xyz_m: List[float]) -> None:
    prec = _op_precision(prim, "xformOp:translate") or UsdGeom.XformOp.PrecisionDouble
    op   = _get_or_add_xform_op(prim, "xformOp:translate", "Translate", prec)
    if prec == UsdGeom.XformOp.PrecisionFloat:
        op.Set(Gf.Vec3f(*xyz_m))
    else:
        op.Set(Gf.Vec3d(*xyz_m))


def set_orientation(prim: Usd.Prim, rpy_deg: List[float]) -> None:
    prec = _op_precision(prim, "xformOp:orient") or UsdGeom.XformOp.PrecisionFloat
    op   = _get_or_add_xform_op(prim, "xformOp:orient", "Orient", prec)
    q    = euler_to_quat(*rpy_deg)
    if prec == UsdGeom.XformOp.PrecisionFloat:
        op.Set(Gf.Quatf(float(q.GetReal()),
                        Gf.Vec3f(*[float(v) for v in q.GetImaginary()])))
    else:
        op.Set(q)


def set_mass(prim: Usd.Prim, mass_kg: float) -> None:
    UsdPhysics.MassAPI.Apply(prim).GetMassAttr().Set(mass_kg)


def set_rigid_flags(prim: Usd.Prim, fixed: bool, kinematic: bool) -> None:
    rb = UsdPhysics.RigidBodyAPI.Apply(prim)
    rb.CreateRigidBodyEnabledAttr(not fixed)
    rb.CreateKinematicEnabledAttr(kinematic or fixed)


def _find_collision_prims(prim: Usd.Prim) -> List[Usd.Prim]:
    results = []
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        results.append(prim)
    for child in prim.GetChildren():
        results.extend(_find_collision_prims(child))
    return results


def bind_physics_material(
    stage: Usd.Stage,
    asset_prim: Usd.Prim,
    mat_name: str,
    friction: float,
    restitution: float,
) -> None:
    mat_path = MATERIAL_PRIM.get(mat_name)
    if mat_path is None:
        carb.log_warn(f"Unknown material '{mat_name}' – skipping.")
        return
    mat_prim = stage.GetPrimAtPath(mat_path)
    if not mat_prim.IsValid():
        carb.log_warn(f"Material prim '{mat_path}' does not exist; skipping.")
        return
    phys_mat = UsdPhysics.MaterialAPI.Apply(mat_prim)
    phys_mat.CreateStaticFrictionAttr(friction)
    phys_mat.CreateDynamicFrictionAttr(friction)
    phys_mat.CreateRestitutionAttr(restitution)
    usd_material = UsdShade.Material(mat_prim)

    def _bind(p: Usd.Prim) -> None:
        UsdShade.MaterialBindingAPI.Apply(p).Bind(
            usd_material,
            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
            materialPurpose="physics",
        )

    collision_prims = _find_collision_prims(asset_prim)
    if collision_prims:
        for cp in collision_prims:
            _bind(cp)
    else:
        _bind(asset_prim)


def setup_angular_drive(
    stage: Usd.Stage,
    joint_path: str,
    damping: float,
    stiffness: float,
) -> UsdPhysics.DriveAPI:
    joint_prim = stage.GetPrimAtPath(joint_path)
    if not joint_prim.IsValid():
        raise RuntimeError(f"RevoluteJoint prim '{joint_path}' does not exist.")
    drive = UsdPhysics.DriveAPI.Apply(joint_prim, "angular")
    drive.CreateTypeAttr("force")
    drive.CreateDampingAttr(damping)
    drive.CreateStiffnessAttr(stiffness)
    drive.CreateTargetVelocityAttr(0.0)

    PhysxSchema.JointStateAPI.Apply(joint_prim, "angular")
    print(f"  [Drive] angular drive configured  damping={damping}  stiffness={stiffness}")
    return drive


def set_drive_velocity(drive: UsdPhysics.DriveAPI, velocity_rad_s: float) -> None:
    drive.GetTargetVelocityAttr().Set(velocity_rad_s)


def compute_board_angular_velocities(
    motion_json_path: str,
) -> tuple[List[float], float]:
    with open(motion_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ey: List[float] = data["board"]["ey"]
    data_fps: float = float(data["FPS"])
    vey = [
        abs(ey[m] - ey[m - 1]) * data_fps
        for m in range(1, len(ey))
    ]
    print(f"  [Motion] read {len(ey)} frames of ey data; computed {len(vey)} angular-velocity segments  fps={data_fps}")
    return vey, data_fps


def configure_scene(
    stage: Usd.Stage,
    config: Dict[str, Any],
    task_name: str,
    material_name: str,
) -> List[str]:
    task    = config["tasks"][task_name]
    dynamic: List[str] = []

    for asset_key in task["assets"]:
        prim_path = ASSET_PRIM.get(asset_key)
        if prim_path is None:
            print(f"  [WARN] '{asset_key}' has no prim path mapping; skipping.")
            continue
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            print(f"  [WARN] Prim '{prim_path}' is not present in the stage; skipping.")
            continue
        if asset_key not in config["assets"]:
            print(f"  [WARN] Asset '{asset_key}' is not listed in the JSON assets configuration; skipping.")
            continue

        all_mats = config["assets"][asset_key]["material"]
        if len(all_mats) == 1:
            actual_mat = next(iter(all_mats.keys()))
            mat_cfg    = next(iter(all_mats.values()))
            if actual_mat != material_name:
                print(f"  [INFO] '{asset_key}' defines only '{actual_mat}'; ignoring requested material '{material_name}'.")
        else:
            actual_mat = material_name
            mat_cfg    = all_mats.get(material_name)
            if mat_cfg is None:
                print(f"  [WARN] '{asset_key}' has no configuration for '{material_name}'; skipping.")
                continue

        fixed     = task["fixed"].get(asset_key, False)
        kinematic = task["kinematic"].get(asset_key, False)

        trans_cfg = task["translation"].get(asset_key, {})
        trans = trans_cfg.get(material_name) or next(iter(trans_cfg.values()), None)
        if trans is None:
            print(f"  [WARN] '{asset_key}' has no translation; skipping.")
            continue
        set_translation(prim, trans)

        orient_cfg = task["orientation"].get(asset_key, {})
        orient = orient_cfg.get(material_name) or next(iter(orient_cfg.values()), [0, 0, 0])
        set_orientation(prim, orient)

        set_mass(prim, mat_cfg["mass"])
        bind_physics_material(stage, prim, actual_mat,
                              float(mat_cfg["friction"]), float(mat_cfg["restitution"]))
        set_rigid_flags(prim, fixed=fixed, kinematic=kinematic)

        status = "FIXED" if fixed else ("KINEMATIC" if kinematic else "DYNAMIC")
        print(
            f"  [{asset_key:>6}]  {status:<10}  "
            f"pos={[round(v, 4) for v in trans]}  "
            f"mass={mat_cfg['mass']} kg  "
            f"mat={actual_mat}  f={mat_cfg['friction']:.4f}  r={mat_cfg['restitution']:.4f}"
        )

        if not fixed and not kinematic:
            dynamic.append(prim_path)

    return dynamic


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


class TrajectoryRecorder:

    def __init__(self, prim_paths: List[str], channels: List[str],
                 fps: float, sim_dt: float) -> None:
        self.prim_paths     = prim_paths
        self.channels       = channels
        self.fps            = fps
        self._step_interval = max(1, round(1.0 / (fps * sim_dt)))
        self._need: Set[str] = {CHANNEL_TO_DIM[ch] for ch in channels
                                if ch in CHANNEL_TO_DIM}
        self._buf: Dict[str, Dict[str, List[float]]] = {
            PRIM_SHORT.get(p, p.split("/")[-1]): {ch: [] for ch in channels}
            for p in prim_paths
        }
        self._step = 0

    def _sample(self, stage: Usd.Stage) -> None:
        tc = Usd.TimeCode.Default()
        for path in self.prim_paths:
            short = PRIM_SHORT.get(path, path.split("/")[-1])
            prim  = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            buf      = self._buf[short]
            world_tf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(tc)

            if "translation" in self._need:
                t = world_tf.ExtractTranslation()
                for ch, v in zip(("x", "y", "z"),
                                 (t[0] * M_TO_MM, t[1] * M_TO_MM, t[2] * M_TO_MM)):
                    if ch in buf:
                        buf[ch].append(round(v, 6))

            if "orientation" in self._need:
                q = Gf.Rotation(world_tf.ExtractRotationMatrix()).GetQuat()
                ro, pi, ya = quat_to_euler_deg(q)
                for ch, v in zip(("roll", "pitch", "yaw"), (ro, pi, ya)):
                    if ch in buf:
                        buf[ch].append(round(v, 6))

            rb = UsdPhysics.RigidBodyAPI(prim)
            if "linear_velocity" in self._need:
                attr = rb.GetVelocityAttr()
                if attr and (v := attr.Get()) is not None:
                    for ch, val in zip(("vx", "vy", "vz"), v):
                        if ch in buf:
                            buf[ch].append(round(float(val), 6))
            if "angular_velocity" in self._need:
                attr = rb.GetAngularVelocityAttr()
                if attr and (w := attr.Get()) is not None:
                    for ch, val in zip(("wx", "wy", "wz"), w):
                        if ch in buf:
                            buf[ch].append(round(float(val), 6))

    def record_initial(self, stage: Usd.Stage) -> None:
        self._sample(stage)

    def record_step(self, stage: Usd.Stage) -> None:
        self._step += 1
        if self._step % self._step_interval != 0:
            return
        self._sample(stage)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"translation unit": "mm"}
        if "orientation"     in self._need: out["orientation unit"] = "degrees"
        if "linear_velocity" in self._need or "angular_velocity" in self._need:
            out["velocity unit"] = "m/s"
        out["fps"]      = self.fps
        out["channels"] = self.channels
        out.update(self._buf)
        return out

    def save(self, path: str) -> None:
        resolved = _resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"\n[Recorder] Saved → {resolved.as_posix()}")
        for name, ch_buf in self._buf.items():
            n = len(next(iter(ch_buf.values()), []))
            print(f"  {name}: {n} samples  channels={list(ch_buf.keys())}")


def main() -> None:
    usd_path   = _resolve_path(CONFIG["usd"]).as_posix()
    json_path  = _resolve_path(CONFIG["json"]).as_posix()
    task_name  = CONFIG["task"]
    mat_name   = CONFIG["material"]
    output     = CONFIG["output"]
    physics_dt = CONFIG["physics_dt"]
    duration   = CONFIG["duration"]

    for label, p in (("USD", usd_path), ("JSON", json_path)):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{label} file does not exist: {p}")

    with open(json_path, "r", encoding="utf-8") as f:
        config: Dict[str, Any] = json.load(f)

    if task_name not in config["tasks"]:
        raise ValueError(f"Task '{task_name}' is not defined. Available tasks: {list(config['tasks'].keys())}")

    task_cfg = config["tasks"][task_name]
    is_task3 = task_cfg["kinematic"].get("board", False)

    rec_cfg       = CONFIG.get("record") or task_cfg.get("record", {})
    record_assets = rec_cfg.get("assets", list(task_cfg["assets"]))
    record_fps    = 30
    record_dim    = list(rec_cfg.get("dim", ["translation"]))
    channels      = resolve_channels(record_dim)

    print("=" * 60)
    print(f"  USD      : {usd_path}")
    print(f"  JSON     : {json_path}")
    print(f"  Task     : {task_name}  ({'kinematic board' if is_task3 else 'free fall'})")
    print(f"  Material : {mat_name}")
    print(f"  Record   : {record_assets} @ {record_fps} Hz  channels={channels}")
    print(f"  Output   : {_resolve_path(output).as_posix()}")
    print("=" * 60)

    print("\n[1/5] open USD stage …")
    open_stage(usd_path)
    stage = get_current_stage()
    print(f"      defaultPrim: {stage.GetDefaultPrim().GetPath()}")

    print("[2/5] Create World …")
    world = World(physics_dt=physics_dt, stage_units_in_meters=1.0)

    print(f"\n[3/5] Configure scene (task='{task_name}', mat='{mat_name}') …")
    dynamic_paths = configure_scene(stage, config, task_name, mat_name)
    print(f"\n      dynamic prims: {dynamic_paths}")

    drive    = None
    vey      = []
    data_fps = record_fps

    if is_task3:
        motion_path = _resolve_path(CONFIG["driving_data"]).as_posix()
        if not os.path.isfile(motion_path):
            raise FileNotFoundError(f"board motion data does not exist: {motion_path}")
        print(f"\n[task-3] Load board motion data: {motion_path}")
        vey, data_fps = compute_board_angular_velocities(motion_path)
        print(f"[task-3] configuration RevoluteJoint Angular Drive …")
    drive = setup_angular_drive(stage, REVOLUTE_JOINT_PATH,
                                CONFIG["drive_damping"], CONFIG["drive_stiffness"])

    record_paths: List[str] = []
    for a in record_assets:
        ppath = ASSET_PRIM.get(a)
        if ppath and ppath in dynamic_paths:
            record_paths.append(ppath)
    if not record_paths:
        record_paths = dynamic_paths
    print(f"      Recording prim: {record_paths}")

    print("[4/5] Initialize recorder …")
    recorder = TrajectoryRecorder(prim_paths=record_paths, channels=channels,
                                  fps=record_fps, sim_dt=physics_dt)

    print("[5/5] Start simulation …")


    recorder.record_initial(stage)
    world.reset()
    t0 = time.perf_counter()

    if not is_task3:

        n_steps      = int(duration / physics_dt)
        log_interval = max(1, n_steps // 10)
        set_drive_velocity(drive, 0)
        for step in range(n_steps):
            recorder.record_step(stage)
            world.step(render=False)

            if step % log_interval == 0 or step == n_steps - 1:
                elapsed  = time.perf_counter() - t0
                eta      = (elapsed / max(step, 1)) * (n_steps - step)
                print(f"  {100.0 * step / n_steps:5.1f}%  "
                      f"step {step:>6}/{n_steps}  "
                      f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")

    else:

        steps_per_frame = max(1, round(1.0 / (data_fps * physics_dt)))
        total_steps     = len(vey) * steps_per_frame
        log_interval    = max(1, total_steps // 10)
        step_global     = 0

        print(f"  board drives: {len(vey)} segments × {steps_per_frame} steps/segments = {total_steps} steps")

        for i, vel in enumerate(vey):
            set_drive_velocity(drive, vel)
            for _ in range(steps_per_frame):
                recorder.record_step(stage)
                world.step(render=False)

                if step_global % log_interval == 0 or step_global == total_steps - 1:
                    elapsed  = time.perf_counter() - t0
                    eta      = (elapsed / max(step_global, 1)) * (total_steps - step_global)
                    print(f"  {100.0 * step_global / total_steps:5.1f}%  "
                          f"seg {i:>4}/{len(vey)}  vel={vel:+.4f} deg/s  "
                          f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")

                step_global += 1

    print(f"\n[Done] Total elapsed time: {time.perf_counter() - t0:.2f}s")
    recorder.save(output)

    print("\n[Inspector] Simulation finished; the window remains open. Close the window or press Ctrl+C to exit.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Inspector] Ctrl+C received; exiting.")
    finally:
        simulation_app.close()
