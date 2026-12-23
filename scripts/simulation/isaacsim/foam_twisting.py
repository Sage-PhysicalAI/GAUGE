
from __future__ import annotations

import gc
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

task = "default"
material = "soft"
trial = "1"

DRIVEN_ASSET = "base-2"

CONFIG = {
    "json": "../../../metadata/deformable/foam twisting.json",
    "output": f"../../../results/isaacsim/foam twisting/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/deformable/foam twisting/json/{material}/{trial}.json",
    "usd": "../../../assets/usd/foam twisting.usd",

    "task": task,
    "material":   material,
    "trial":      trial,
    "physics_dt": 1.0 / 900,
}


_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(path, *, base_dir: Path = _SCRIPT_DIR) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p).resolve()


DRIVEN_MOTION_KEY = "base"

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
    "base-1":      "/World/assets/base_1",
    "base-2":      "/World/assets/base_2",
    "foam":        "/World/assets/foam",
    "GroundPlane": "/World/assets/GroundPlane",
}

FOAM_SIM_MESH       = "/World/assets/foam/simulation_mesh"
FOAM_COLLISION_MESH = "/World/assets/foam/collision_mesh"

MATERIAL_PRIM: Dict[str, str] = {
    m: f"/World/materials/{m}" for m in ("soft", "hard")
}
MATERIAL_SCOPE = "/World/materials"
PHYSICS_SCENE_PATH = "/World/PhysicsScene"

M_TO_MM = 1_000.0

from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False, "renderer": "RayTracedLighting",  "experience": "C:/software/anaconda3/envs/isaacsim/Lib/site-packages/isaacsim/apps/isaacsim.exp.full.kit"})

import numpy as np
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


def ensure_rigid_material(stage: Usd.Stage, mat_name: str,
                          friction: float, restitution: float) -> UsdShade.Material:

    mat_path = MATERIAL_PRIM.get(mat_name, f"{MATERIAL_SCOPE}/{mat_name}")
    mat_prim = stage.GetPrimAtPath(mat_path)
    if not mat_prim.IsValid():
        UsdShade.Material.Define(stage, mat_path)
        mat_prim = stage.GetPrimAtPath(mat_path)
        print(f"  [Material] rigid-body physics material '{mat_path}' does not exist; creating it.")
    phys_mat = UsdPhysics.MaterialAPI.Apply(mat_prim)
    phys_mat.CreateStaticFrictionAttr(friction)
    phys_mat.CreateDynamicFrictionAttr(friction)
    phys_mat.CreateRestitutionAttr(restitution)
    return UsdShade.Material(mat_prim)


def bind_material_to_asset(asset_prim: Usd.Prim, usd_material: UsdShade.Material) -> None:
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


def bind_deformable_material(stage: Usd.Stage, sim_mesh_prim: Usd.Prim,
                             mat_name: str, mat_cfg: Dict[str, Any]) -> None:

    mat_path = MATERIAL_PRIM.get(mat_name)
    if mat_path is None:
        raise ValueError(f"Unknown foam material '{mat_name}'. Available materials: {list(MATERIAL_PRIM)}")
    mat_prim = stage.GetPrimAtPath(mat_path)
    if not mat_prim.IsValid():
        raise RuntimeError(f"Material prim '{mat_path}' is not present in the stage.")

    required = ("young", "poisson", "friction", "mass")
    missing  = [k for k in required if k not in mat_cfg]
    if missing:
        raise ValueError(
            f"foam material '{mat_name}' configuration is missing required fields {missing}; "
            f"Check foam_twisting.json at assets.foam.material.{mat_name}."
        )

    young, poisson = float(mat_cfg["young"]), float(mat_cfg["poisson"])
    if young <= 0 or not (0.0 <= poisson < 0.5):
        carb.log_warn(
            f"[suspicious values] foam material '{mat_name}': young={young}, poisson={poisson}."
            "Normal FEM materials should have young > 0 and 0 <= poisson < 0.5; "
            "verify that these two fields are correct in foam_twisting.json."
        )
    print(
        f"  [DIAG]   foam material values: young={young}, poisson={poisson}; "
        f"{'(suspicious; see the warning above)' if (young <= 0 or not (0.0 <= poisson < 0.5)) else '(OK)'}"
    )

    mat_prim.ApplyAPI("OmniPhysicsBaseMaterialAPI")
    mat_prim.GetAttribute("omniphysics:dynamicFriction").Set(float(mat_cfg["friction"]))

    mat_prim.ApplyAPI("OmniPhysicsDeformableMaterialAPI")
    mat_prim.GetAttribute("omniphysics:youngsModulus").Set(young)
    mat_prim.GetAttribute("omniphysics:poissonsRatio").Set(poisson)

    UsdShade.MaterialBindingAPI.Apply(sim_mesh_prim).Bind(
        UsdShade.Material(mat_prim),
        bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        materialPurpose="physics",
    )

    body_root = sim_mesh_prim.GetParent()
    if not body_root.IsValid():
        carb.log_warn(
            f"'{FOAM_SIM_MESH}' has no valid parent prim. "
            "Falling back to applying OmniPhysicsDeformableBodyAPI to the simulation mesh itself; "
            "the render mesh may not follow deformation."
        )
        body_root = sim_mesh_prim
    body_root.ApplyAPI("OmniPhysicsDeformableBodyAPI")
    body_root.GetAttribute("omniphysics:mass").Set(float(mat_cfg["mass"]))

    print(
        f"  [foam]  DEFORMABLE-VOLUME  mat={mat_name}  mass={mat_cfg['mass']} kg  "
        f"E={mat_cfg['young']:.0f}  nu={mat_cfg['poisson']}  f={mat_cfg['friction']:.4f}  "
        f"body_root={body_root.GetPath()}"
    )


def _diagnose_scene_config(config: Dict[str, Any], task_cfg: Dict[str, Any]) -> None:

    assets = task_cfg.get("assets", [])
    print(f"  [DIAG] task.assets = {assets}")
    print(f"  [DIAG] asset names defined in the global configuration = {list(config.get('assets', {}).keys())}")
    for asset_key in assets:
        prim_path = ASSET_PRIM.get(asset_key)
        has_translation = asset_key in task_cfg.get("translation", {})
        has_orientation = asset_key in task_cfg.get("orientation", {})
        mats = (config.get("assets", {}).get(asset_key, {}) or {}).get("material") or {}
        fixed_flag     = task_cfg.get("fixed", {}).get(asset_key)
        kinematic_flag = task_cfg.get("kinematic", {}).get(asset_key)
        print(
            f"  [DIAG]   '{asset_key}': prim_map={'OK' if prim_path else 'MISSING'}  "
            f"translation={'OK' if has_translation else 'MISSING'}  "
            f"orientation={'OK' if has_orientation else 'default[0,0,0]'}  "
            f"fixed={fixed_flag}  kinematic={kinematic_flag}  "
            f"material_keys={list(mats.keys()) if mats else 'NONE'}"
        )
    if DRIVEN_ASSET in assets:
        is_kinematic = task_cfg.get("kinematic", {}).get(DRIVEN_ASSET)
        is_fixed     = task_cfg.get("fixed", {}).get(DRIVEN_ASSET)
        print(f"  [DIAG] DRIVEN_ASSET='{DRIVEN_ASSET}'  "
              f"Asset JSON: fixed={is_fixed}, kinematic={is_kinematic}; "
              f"{'(OK: kinematic and not fixed, as expected)' if (is_kinematic and not is_fixed) else '(Warning: expected kinematic and not fixed; check whether DRIVEN_ASSET is configured correctly)'}")


def configure_scene(stage: Usd.Stage, config: Dict[str, Any],
                    task_name: str, material_name: str) -> None:

    task_cfg = config["tasks"][task_name]
    _diagnose_scene_config(config, task_cfg)

    for asset_key in task_cfg["assets"]:
        print(f"  [DIAG] → Begin processing asset '{asset_key}' ...")
        prim_path = ASSET_PRIM.get(asset_key)
        if prim_path is None:
            print(f"  [WARN] '{asset_key}' has no prim path mapping; skipping.")
            continue
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            print(f"  [WARN] Prim '{prim_path}' is not present in the stage; skipping.")
            continue

        set_translation(prim, task_cfg["translation"][asset_key])
        set_orientation(prim, task_cfg["orientation"].get(asset_key, [0, 0, 0]))

        if asset_key == "foam":

            sim_mesh = stage.GetPrimAtPath(FOAM_SIM_MESH)
            print(f"  [DIAG]   sim_mesh '{FOAM_SIM_MESH}' valid={sim_mesh.IsValid()}")
            if not sim_mesh.IsValid():
                raise RuntimeError(f"foam simulation mesh '{FOAM_SIM_MESH}' not in the stage.")
            has_deformable_api = sim_mesh.HasAPI("OmniPhysicsVolumeDeformableSimAPI")
            print(f"  [DIAG]   OmniPhysicsVolumeDeformableSimAPI present={has_deformable_api}")
            if not has_deformable_api:
                try:

                    has_legacy_api = sim_mesh.HasAPI("PhysxDeformableBodyAPI")
                except Exception:
                    has_legacy_api = None
                if has_legacy_api:
                    carb.log_warn(
                        f"'{FOAM_SIM_MESH}' uses the removed legacy PhysxDeformableBodyAPI. "
                        "Migrate this USD asset to the new schema with Asset Validator; this cannot be fixed by changing Python code."
                    )
                else:
                    carb.log_warn(
                        f"'{FOAM_SIM_MESH}' does not use OmniPhysicsVolumeDeformableSimAPI. "
                        "Verify that the USD asset defines foam as a volume deformable using the new Omni Physics schema."
                    )

            collision_mesh = stage.GetPrimAtPath(FOAM_COLLISION_MESH)
            has_collision_api = collision_mesh.HasAPI(UsdPhysics.CollisionAPI) if collision_mesh.IsValid() else None
            print(f"  [DIAG]   collision_mesh '{FOAM_COLLISION_MESH}' "
                  f"valid={collision_mesh.IsValid()}  CollisionAPI present={has_collision_api}")

            body_root = sim_mesh.GetParent()
            for label, prim_ in (("sim_mesh", sim_mesh), ("body_root", body_root)):
                try:
                    has_body_api = prim_.HasAPI("PhysxVolumeDeformableBodyAPI")
                    self_collision = (
                        prim_.GetAttribute("physxDeformableBody:selfCollision").Get()
                        if has_body_api else None
                    )
                except Exception:
                    has_body_api, self_collision = None, None
                print(
                    f"  [DIAG]   [{label}] '{prim_.GetPath()}' "
                    f"PhysxVolumeDeformableBodyAPI present={has_body_api}  selfCollision={self_collision}"
                )
            if body_root.IsValid():
                children = [c.GetName() for c in body_root.GetChildren()]
                print(f"  [DIAG]   body_root child nodes = {children} (the render mesh must be inside this node to update)")
            foam_mats = config["assets"]["foam"]["material"]
            print(f"  [DIAG]   available foam materials = {list(foam_mats.keys())}; requested for this run: '{material_name}'")
            mat_cfg = foam_mats.get(material_name)
            if mat_cfg is None:
                raise ValueError(f"No configuration was found for foam material '{material_name}'.")
            mat_prim_path = MATERIAL_PRIM.get(material_name)
            mat_prim_valid = stage.GetPrimAtPath(mat_prim_path).IsValid() if mat_prim_path else False
            print(f"  [DIAG]   material prim '{mat_prim_path}' valid={mat_prim_valid}")
            bind_deformable_material(stage, sim_mesh, material_name, mat_cfg)
            continue

        all_mats = config["assets"].get(asset_key, {}).get("material") or {}
        if not all_mats:

            print(f"  [INFO] '{asset_key}' material is not configured; skipping material and mass setup.")
            continue
        actual_mat = next(iter(all_mats.keys()))
        mat_cfg    = next(iter(all_mats.values()))
        if actual_mat != material_name:
            print(f"  [INFO] '{asset_key}' defines only '{actual_mat}'; ignoring requested material '{material_name}'.")
        print(f"  [DIAG]   '{asset_key}' mat_cfg={mat_cfg}")

        fixed     = task_cfg["fixed"].get(asset_key, False)
        kinematic = task_cfg["kinematic"].get(asset_key, False)

        set_mass(prim, float(mat_cfg["mass"]))
        usd_material = ensure_rigid_material(
            stage, actual_mat, float(mat_cfg["friction"]), float(mat_cfg["restitution"]))
        bind_material_to_asset(prim, usd_material)
        set_rigid_flags(prim, fixed=fixed, kinematic=kinematic)

        status = "FIXED" if fixed else ("KINEMATIC" if kinematic else "DYNAMIC")
        print(
            f"  [{asset_key:>7}]  {status:<10}  "
            f"pos={[round(v, 5) for v in task_cfg['translation'][asset_key]]}  "
            f"mass={mat_cfg['mass']} kg  mat={actual_mat}  "
            f"f={mat_cfg['friction']:.4f}  r={mat_cfg['restitution']:.4f}"
        )

GPU_MAX_DEFORMABLE_VOLUME_CONTACTS = 16 * 1_048_576


def enable_gpu_dynamics(stage: Usd.Stage) -> None:

    scene_prim = stage.GetPrimAtPath(PHYSICS_SCENE_PATH)
    if not scene_prim.IsValid():
        raise RuntimeError(f"PhysicsScene '{PHYSICS_SCENE_PATH}' not in the stage.")
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
    physx_scene.CreateEnableGPUDynamicsAttr(True)
    physx_scene.CreateBroadphaseTypeAttr("GPU")
    try:
        physx_scene.CreateGpuMaxDeformableVolumeContactsAttr(GPU_MAX_DEFORMABLE_VOLUME_CONTACTS)
    except AttributeError:
        scene_prim.GetAttribute("physxScene:gpuMaxDeformableVolumeContacts").Set(
            GPU_MAX_DEFORMABLE_VOLUME_CONTACTS
        )
    print(
        f"  [Physics] GPU dynamics = True, broadphase = GPU, "
        f"gpuMaxDeformableVolumeContacts={GPU_MAX_DEFORMABLE_VOLUME_CONTACTS:,}"
    )


def _wrap_deg(delta: float) -> float:

    return (delta + 180.0) % 360.0 - 180.0


def compute_driven_angular_velocity(motion_json_path: str, key: str = DRIVEN_MOTION_KEY):

    with open(motion_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if key not in data:
        raise KeyError(
            f"motion data '{motion_json_path}' is missing key '{key}'; "
            f"available keys: {list(data.keys())}; verify that DRIVEN_MOTION_KEY is set correctly."
        )
    if "ez" not in data[key]:
        raise KeyError(
            f"motion data '{motion_json_path}' of '{key}' is missing angle channel 'ez'; "
            f"actual values: {list(data[key].keys())}."
        )
    ez = data[key]["ez"]
    data_fps = float(data["FPS"])
    wz = [_wrap_deg(ez[m] - ez[m - 1]) * data_fps for m in range(1, len(ez))]
    w_max = max(abs(w) for w in wz)
    print(f"  [Motion] read {len(ez)} frames of '{key}.ez' data; "
          f"Compute {len(wz)} angular-velocity segments  fps={data_fps}  |w|max={w_max:.3f} deg/s")
    return wz, data_fps


def get_deformable_world_points(stage: Usd.Stage, sim_mesh_path: str) -> np.ndarray:

    prim = stage.GetPrimAtPath(sim_mesh_path)
    point_based = UsdGeom.PointBased(prim)
    pts_local = np.asarray(point_based.GetPointsAttr().Get(), dtype=np.float64)
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.asarray(
        [xf.Transform(Gf.Vec3d(*p)) for p in pts_local], dtype=np.float64)


def find_marker_vertices(stage: Usd.Stage, sim_mesh_path: str,
                         markers_m: List[List[float]]):

    world_pts = get_deformable_world_points(stage, sim_mesh_path)
    markers   = np.asarray(markers_m, dtype=np.float64)
    dists = np.linalg.norm(world_pts[None, :, :] - markers[:, None, :], axis=2)
    indices = dists.argmin(axis=1)
    d_min   = dists.min(axis=1)

    print(f"  [Markers] foam node count {len(world_pts)}; marker count {len(markers)}")
    for k, (idx, d) in enumerate(zip(indices, d_min)):
        p = world_pts[idx]
        print(f"    marker_{k:02d} {markers[k].round(4).tolist()}"
              f" → node {idx:>5}  pos={p.round(4).tolist()}  dist={d * M_TO_MM:.2f} mm")
    if len(set(indices.tolist())) < len(indices):
        carb.log_warn("Multiple markers matched the same node; check marker placement or mesh resolution.")
    return indices.tolist(), d_min.tolist()


class MarkerRecorder:

    def __init__(self, sim_mesh_path: str, vertex_indices: List[int],
                 match_dist_m: List[float], channels: List[str],
                 fps: float, sim_dt: float) -> None:
        self.sim_mesh_path  = sim_mesh_path
        self.vertex_indices = list(vertex_indices)
        self.match_dist_m   = list(match_dist_m)
        self.channels       = channels
        self.fps            = fps
        self._step_interval = max(1, round(1.0 / (fps * sim_dt)))
        unsupported = [ch for ch in channels if CHANNEL_TO_DIM.get(ch) != "translation"]
        if unsupported:
            carb.log_warn(f"Markers support only translation channels; ignoring: {unsupported}")
        self._names = [f"marker_{k:02d}" for k in range(len(vertex_indices))]
        self._buf: Dict[str, Dict[str, List[float]]] = {
            name: {ch: [] for ch in channels if CHANNEL_TO_DIM.get(ch) == "translation"}
            for name in self._names
        }
        self._step = 0

    def _sample(self, stage: Usd.Stage) -> None:
        prim = stage.GetPrimAtPath(self.sim_mesh_path)
        if not prim.IsValid():
            return
        point_based = UsdGeom.PointBased(prim)
        pts = point_based.GetPointsAttr().Get()
        if pts is None:
            return
        xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        for name, vid in zip(self._names, self.vertex_indices):
            p = pts[vid]
            w = xf.Transform(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
            buf = self._buf[name]
            for ch, v in zip(("x", "y", "z"), (w[0], w[1], w[2])):
                if ch in buf:
                    buf[ch].append(round(v * M_TO_MM, 6))

    def record_initial(self, stage: Usd.Stage) -> None:
        self._sample(stage)

    def record_step(self, stage: Usd.Stage) -> None:
        self._step += 1
        if self._step % self._step_interval != 0:
            return
        self._sample(stage)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "translation unit": "mm",
            "fps":       self.fps,
            "channels":  [ch for ch in self.channels
                          if CHANNEL_TO_DIM.get(ch) == "translation"],
            "vertex_indices": {name: int(vid)
                               for name, vid in zip(self._names, self.vertex_indices)},
            "match_distance_mm": {name: round(d * M_TO_MM, 4)
                                  for name, d in zip(self._names, self.match_dist_m)},
        }
        out.update(self._buf)
        return out

    def save(self, path: str) -> None:
        resolved = _resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with open(resolved, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"\n[Recorder] Saved → {resolved.as_posix()}")
        n = len(next(iter(self._buf.values()))["x"]) if self._buf else 0
        print(f"  {len(self._names)} markers × {n} samples  "
              f"channels={list(next(iter(self._buf.values())).keys())}")


def main() -> None:
    usd_path   = _resolve_path(CONFIG["usd"]).as_posix()
    json_path  = _resolve_path(CONFIG["json"]).as_posix()
    task_name  = CONFIG["task"]
    mat_name   = CONFIG["material"]
    motion_path = _resolve_path(CONFIG["driving_data"]).as_posix()
    output     = CONFIG["output"]
    physics_dt = CONFIG["physics_dt"]

    for label, p in (("USD", usd_path), ("JSON", json_path),
                     ("MOTION", motion_path)):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{label} file does not exist: {p}")

    with open(json_path, "r", encoding="utf-8") as f:
        config: Dict[str, Any] = json.load(f)

    if task_name not in config["tasks"]:
        raise ValueError(f"Task '{task_name}' is not defined. Available tasks: {list(config['tasks'].keys())}")
    task_cfg = config["tasks"][task_name]

    rec_cfg       = task_cfg.get("record", {})
    record_assets = rec_cfg.get("assets", ["markers"])
    record_fps    = 30
    record_dim    = list(rec_cfg.get("dim", ["x", "y", "z"]))
    channels: List[str] = []
    seen: set = set()
    for d in record_dim:
        for ch in DIM_TO_CHANNELS.get(d, []):
            if ch not in seen:
                seen.add(ch)
                channels.append(ch)
    if "markers" not in record_assets:
        carb.log_warn(f"record.assets={record_assets} does not include 'markers'; foam twisting still records markers.")

    markers_m: List[List[float]] = config["markers"]["translation"]

    print("=" * 60)
    print(f"  USD      : {usd_path}")
    print(f"  JSON     : {json_path}")
    print(f"  Task     : {task_name}  (deformable VOLUME foam, elastic cuboid torsion)")
    print(f"  Material : {mat_name}  (bound to foam)")
    print(f"  Driven   : {DRIVEN_ASSET}  (kinematic, press foam twisting.json of fixed/kinematic fields)")
    print(f"  Record   : {len(markers_m)} markers @ {record_fps} Hz  channels={channels}")
    print(f"  Output   : {_resolve_path(output).as_posix()}")
    print("=" * 60)

    print("\n[1/6] open USD stage …")
    open_stage(usd_path)
    stage = get_current_stage()
    print(f"      defaultPrim: {stage.GetDefaultPrim().GetPath()}")

    print("[2/6] Create World (deformable requires GPU pipeline)…")
    world = World(physics_dt=physics_dt, stage_units_in_meters=1.0)
    enable_gpu_dynamics(stage)

    print(f"\n[3/6] Configure scene (task='{task_name}', mat='{mat_name}') …")
    configure_scene(stage, config, task_name, mat_name)

    print(f"\n[4/6] Load {DRIVEN_ASSET} angular-velocity motion data …")
    wz, data_fps = compute_driven_angular_velocity(motion_path)
    steps_per_frame = max(1, round(1.0 / (data_fps * physics_dt)))

    print("\n[5/6] Initialize physics and locate markers …")

    vertex_indices, match_dists = find_marker_vertices(stage, FOAM_SIM_MESH, markers_m)
    recorder = MarkerRecorder(
        sim_mesh_path=FOAM_SIM_MESH,
        vertex_indices=vertex_indices,
        match_dist_m=match_dists,
        channels=channels,
        fps=record_fps,
        sim_dt=physics_dt,
    )
    recorder.record_initial(stage)
    world.reset()

    print("\n[6/6] Start simulation …")
    driven_prim = stage.GetPrimAtPath(ASSET_PRIM[DRIVEN_ASSET])

    driven_rpy = list(task_cfg["orientation"].get(DRIVEN_ASSET, [0.0, 0.0, 0.0]))

    total_steps  = len(wz) * steps_per_frame
    log_interval = max(1, total_steps // 10)
    step_global  = 0
    t0 = time.perf_counter()

    print(f"  {DRIVEN_ASSET} drives: {len(wz)} segments × {steps_per_frame} steps/segments = {total_steps} steps")

    for i in range(len(wz)):
        w = wz[i]
        for _ in range(steps_per_frame):

            driven_rpy[2] += w * physics_dt
            set_orientation(driven_prim, driven_rpy)

            recorder.record_step(stage)
            world.step(render=False)

            if step_global % log_interval == 0 or step_global == total_steps - 1:
                elapsed = time.perf_counter() - t0
                eta     = (elapsed / max(step_global, 1)) * (total_steps - step_global)
                print(f"  {100.0 * step_global / total_steps:5.1f}%  "
                      f"seg {i:>4}/{len(wz)}  w={w:+.4f} deg/s  yaw={driven_rpy[2]:+.2f}°  "
                      f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s")
            step_global += 1

    print(f"\n[Done] Total elapsed time: {time.perf_counter() - t0:.2f}s")
    recorder.save(output)

    print("\n[Inspector] Simulation finished; the window remains open. Close the window or press Ctrl+C to exit.")
    while simulation_app.is_running():
        simulation_app.update()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Inspector] Ctrl+C received; exiting.")
    except Exception:

        print("\n[ERROR] The main flow raised an unhandled exception; full traceback follows:")
        traceback.print_exc()
    finally:

        try:
            if World.instance() is not None:
                World.clear_instance()
        except Exception:
            pass
        gc.collect()
        simulation_app.close()
