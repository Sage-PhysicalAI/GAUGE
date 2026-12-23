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
material = "satin"
data_material = {
    "oxford": "Oxford fabric", "leather": "synthetic leather", "nylon": "nylon taslan",
    "cotton": "rayon", "satin": "satin", "suit": "uniform cloth",
}.get(material, material)
trial = "1"

CONFIG = {
    "json": "../../../metadata/textile/textile bending.json",
    "output": f"../../../results/isaacsim/textile bending/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/textile/textile bending/json/{data_material}/{trial}.json",
    "usd": "../../../assets/usd/textile bending.usd",

    "task": task,
    "material":   material,
    "trial":      trial,
    "physics_dt": 1.0 / 180.0,
}


_SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(path, *, base_dir: Path = _SCRIPT_DIR) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p).resolve()


ROD_MOTION_KEY = "rod_move"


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
    "rod_fixed":   "/World/assets/rod_fixed",
    "rod_move":    "/World/assets/rod_move",
    "textile":     "/World/assets/textile",
    "GroundPlane": "/World/assets/GroundPlane",
}

TEXTILE_SIM_MESH = "/World/assets/textile/simulation_mesh"

MATERIAL_PRIM: Dict[str, str] = {
    m: f"/World/materials/{m}"
    for m in ("oxford", "leather", "nylon", "cotton", "satin", "suit")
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


def bind_deformable_surface_material(stage: Usd.Stage, sim_mesh_prim: Usd.Prim,
                                     mat_name: str, mat_cfg: Dict[str, Any]) -> None:
    mat_path = MATERIAL_PRIM.get(mat_name)
    if mat_path is None:
        raise ValueError(f"Unknown textile material '{mat_name}'. Available materials: {list(MATERIAL_PRIM)}")
    mat_prim = stage.GetPrimAtPath(mat_path)
    if not mat_prim.IsValid():
        raise RuntimeError(f"Material prim '{mat_path}' is not present in the stage.")


    _NU_DEFAULT, _NU_CAP = 0.30, 0.45

    def _get_field(cfg, *keys):
        for _k in keys:
            if _k in cfg:
                return float(cfg[_k])
        raise KeyError(
            f"textile material '{mat_name}' is missing fields {keys}; cannot infer the values. "
            f"Available fields: {list(cfg.keys())}"
        )

    if "young" not in mat_cfg or "poisson" not in mat_cfg:
        _K_s  = _get_field(mat_cfg, "stretch stiffness", "stretch_stiffness")
        _K_sh = _get_field(mat_cfg, "shear stiffness", "shear_stiffness")
        _t    = _get_field(mat_cfg, "thickness")
        if _K_s <= 0.0 or _t <= 0.0:
            raise ValueError(
                f"textile material '{mat_name}': stretch stiffness and thickness must be positive; "
                f"Received K_s={_K_s}, t={_t}"
            )
        _nu_ideal = (1.0 - 2.0 * _K_sh / _K_s) if _K_sh > 0.0 else float("-inf")
        if 0.0 <= _nu_ideal < 0.5:
            _nu, _mode = _nu_ideal, "exact (stretch and shear both match)"
        elif _nu_ideal >= 0.5:
            _nu, _mode = _NU_CAP, "clamped (shear is too low; using stretch as the reference)"
        else:
            _nu, _mode = _NU_DEFAULT, "default (shear is too high or missing; using stretch as the reference)"
        _E = _K_s * (1.0 - _nu * _nu) / _t
        mat_cfg["young"], mat_cfg["poisson"] = _E, _nu
        _G = _E / (2.0 * (1.0 + _nu))
        _K_sh_eff = _G * _t
        _warn = "" if _mode.startswith("exact") else "  ⚠ shear does not match (anisotropic)"
        print(
            f"  [derive]  '{mat_name}': K_s={_K_s:.3f} K_sh(json)={_K_sh:.3f} "
            f"(ratio={_K_s/_K_sh if _K_sh>0 else float('inf'):.2f}) "
            f"ν_ideal={_nu_ideal:.3f} → ν={_nu:.4f}  E={_E:.3f} Pa ({_E/1e6:.3f} MPa)  "
            f"K_sh_eff={_K_sh_eff:.2f}  mode={_mode}{_warn}"
        )


    if "surface_bend_stiffness" not in mat_cfg:
        _k_theta = _get_field(mat_cfg, "bend stiffness", "bend_stiffness")
        _t_bend  = _get_field(mat_cfg, "thickness")
        mat_cfg["surface_bend_stiffness"] = _k_theta / (4.0 * _t_bend ** 3)
        print(
            f"  [derive]  '{mat_name}': bend k_θ={_k_theta:.6e} N·m/rad  t={_t_bend:.3e} m  "
            f"→ surfaceBendStiffness={mat_cfg['surface_bend_stiffness']:.4f} Pa"
        )

    required = ("young", "poisson", "friction", "mass")
    missing  = [k for k in required if k not in mat_cfg]
    if missing:
        raise ValueError(
            f"textile material '{mat_name}' configuration is missing required fields {missing}; "
            f"Check C-12.json at assets.textile.material.{mat_name}."
        )


    young, poisson = float(mat_cfg["young"]), float(mat_cfg["poisson"])
    if young <= 0 or not (0.0 <= poisson < 0.5):
        carb.log_warn(
            f"[suspicious values] textile material '{mat_name}': young={young}, poisson={poisson}."
            "Normal FEM textile materials should have young > 0 and 0 <= poisson < 0.5; "
            "the current value in C-12.json is likely a placeholder; verify that real material values have been provided."
        )
    print(
        f"  [DIAG]   textile material values: young={young}, poisson={poisson}; "
        f"{'(suspicious; see the warning above)' if (young <= 0 or not (0.0 <= poisson < 0.5)) else '(OK)'}"
    )

    mat_prim.ApplyAPI("OmniPhysicsBaseMaterialAPI")
    mat_prim.GetAttribute("omniphysics:dynamicFriction").Set(float(mat_cfg["friction"]))

    mat_prim.ApplyAPI("OmniPhysicsDeformableMaterialAPI")
    mat_prim.GetAttribute("omniphysics:youngsModulus").Set(young)
    mat_prim.GetAttribute("omniphysics:poissonsRatio").Set(poisson)
    mat_prim.GetAttribute("omniphysics:surfaceBendStiffness").Set(float(mat_cfg["surface_bend_stiffness"]))

    UsdShade.MaterialBindingAPI.Apply(sim_mesh_prim).Bind(
        UsdShade.Material(mat_prim),
        bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        materialPurpose="physics",
    )

    body_root = sim_mesh_prim.GetParent()
    if not body_root.IsValid():
        carb.log_warn(
            f"'{TEXTILE_SIM_MESH}' has no valid parent prim. "
            "Falling back to applying OmniPhysicsDeformableBodyAPI to the simulation mesh itself; "
            "textile_40_40 may not follow deformation."
        )
        body_root = sim_mesh_prim
    body_root.ApplyAPI("OmniPhysicsDeformableBodyAPI")
    body_root.GetAttribute("omniphysics:mass").Set(float(mat_cfg["mass"]))

    print(
        f"  [textile]  DEFORMABLE  mat={mat_name}  mass={mat_cfg['mass']} kg  "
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
        print(
            f"  [DIAG]   '{asset_key}': prim_map={'OK' if prim_path else 'MISSING'}  "
            f"translation={'OK' if has_translation else 'MISSING'}  "
            f"orientation={'OK' if has_orientation else 'default[0,0,0]'}  "
            f"material_keys={list(mats.keys()) if mats else 'NONE'}"
        )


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

        if asset_key == "textile":

            sim_mesh = stage.GetPrimAtPath(TEXTILE_SIM_MESH)
            print(f"  [DIAG]   sim_mesh '{TEXTILE_SIM_MESH}' valid={sim_mesh.IsValid()}")
            if not sim_mesh.IsValid():
                raise RuntimeError(f"textilesimulation mesh '{TEXTILE_SIM_MESH}' not in the stage.")
            has_deformable_api = sim_mesh.HasAPI("OmniPhysicsSurfaceDeformableSimAPI")
            print(f"  [DIAG]   OmniPhysicsSurfaceDeformableSimAPI present={has_deformable_api}")
            if not has_deformable_api:
                try:
                    has_legacy_api = sim_mesh.HasAPI("PhysxDeformableSurfaceAPI")
                except Exception:
                    has_legacy_api = None
                if has_legacy_api:
                    carb.log_warn(
                        f"'{TEXTILE_SIM_MESH}' uses the removed legacy PhysxDeformableSurfaceAPI. "
                        "Migrate this USD asset to the new schema with Asset Validator; this cannot be fixed by changing Python code."
                    )
                else:
                    carb.log_warn(
                        f"'{TEXTILE_SIM_MESH}' does not use OmniPhysicsSurfaceDeformableSimAPI. "
                        "Verify that the USD asset defines the textile as a surface deformable using the new Omni Physics schema."
                    )


            body_root = sim_mesh.GetParent()
            for label, prim_ in (("sim_mesh", sim_mesh), ("body_root", body_root)):
                try:
                    has_body_api = prim_.HasAPI("PhysxSurfaceDeformableBodyAPI")
                    self_collision = (
                        prim_.GetAttribute("physxDeformableBody:selfCollision").Get()
                        if has_body_api else None
                    )
                except Exception:
                    has_body_api, self_collision = None, None
                print(
                    f"  [DIAG]   [{label}] '{prim_.GetPath()}' "
                    f"PhysxSurfaceDeformableBodyAPI present={has_body_api}  selfCollision={self_collision}"
                )
            if body_root.IsValid():
                children = [c.GetName() for c in body_root.GetChildren()]
                print(f"  [DIAG]   body_root child nodes = {children} (textile_40_40 must be inside this node to update the render mesh)")
            textile_mats = config["assets"]["textile"]["material"]
            print(f"  [DIAG]   available textile materials = {list(textile_mats.keys())}; requested for this run: '{material_name}'")
            mat_cfg = textile_mats.get(material_name)
            if mat_cfg is None:
                raise ValueError(f"No configuration was found for textile material '{material_name}'.")
            mat_prim_path = MATERIAL_PRIM.get(material_name)
            mat_prim_valid = stage.GetPrimAtPath(mat_prim_path).IsValid() if mat_prim_path else False
            print(f"  [DIAG]   material prim '{mat_prim_path}' valid={mat_prim_valid}")
            bind_deformable_surface_material(stage, sim_mesh, material_name, mat_cfg)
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
            f"  [{asset_key:>9}]  {status:<10}  "
            f"pos={[round(v, 5) for v in task_cfg['translation'][asset_key]]}  "
            f"mass={mat_cfg['mass']} kg  mat={actual_mat}  "
            f"f={mat_cfg['friction']:.4f}  r={mat_cfg['restitution']:.4f}"
        )


GPU_MAX_DEFORMABLE_SURFACE_CONTACTS = 16 * 1_048_576


def enable_gpu_dynamics(stage: Usd.Stage) -> None:
    scene_prim = stage.GetPrimAtPath(PHYSICS_SCENE_PATH)
    if not scene_prim.IsValid():
        raise RuntimeError(f"PhysicsScene '{PHYSICS_SCENE_PATH}' not in the stage.")
    physx_scene = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
    physx_scene.CreateEnableGPUDynamicsAttr(True)
    physx_scene.CreateBroadphaseTypeAttr("GPU")
    try:
        physx_scene.CreateGpuMaxDeformableSurfaceContactsAttr(GPU_MAX_DEFORMABLE_SURFACE_CONTACTS)
    except AttributeError:
        scene_prim.GetAttribute("physxScene:gpuMaxDeformableSurfaceContacts").Set(
            GPU_MAX_DEFORMABLE_SURFACE_CONTACTS
        )
    print(
        f"  [Physics] GPU dynamics = True, broadphase = GPU, "
        f"gpuMaxDeformableSurfaceContacts={GPU_MAX_DEFORMABLE_SURFACE_CONTACTS:,}"
    )


def compute_rod_velocities(motion_json_path: str, rod_key: str = ROD_MOTION_KEY):
    with open(motion_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if rod_key not in data:
        raise KeyError(
            f"motion data '{motion_json_path}' is missing key '{rod_key}'; "
            f"available keys: {list(data.keys())}; verify that ROD_MOTION_KEY is set correctly."
        )
    x, y, z = data[rod_key]["x"], data[rod_key]["y"], data[rod_key]["z"]
    data_fps = float(data["FPS"])
    vx = [(x[m] - x[m - 1]) / 1000.0 * data_fps for m in range(1, len(x))]
    vy = [(y[m] - y[m - 1]) / 1000.0 * data_fps for m in range(1, len(y))]
    vz = [(z[m] - z[m - 1]) / 1000.0 * data_fps for m in range(1, len(z))]
    print(f"  [Motion] read {len(x)} frames of '{rod_key}' data; computed {len(vx)} velocity segments  fps={data_fps}")
    return vx, vy, vz, data_fps


def get_cloth_world_points(stage: Usd.Stage, sim_mesh_path: str) -> np.ndarray:
    prim = stage.GetPrimAtPath(sim_mesh_path)
    mesh = UsdGeom.Mesh(prim)
    pts_local = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.asarray(
        [xf.Transform(Gf.Vec3d(*p)) for p in pts_local], dtype=np.float64)


def find_marker_vertices(stage: Usd.Stage, sim_mesh_path: str,
                         markers_m: List[List[float]]):
    world_pts = get_cloth_world_points(stage, sim_mesh_path)
    markers   = np.asarray(markers_m, dtype=np.float64)
    dists = np.linalg.norm(world_pts[None, :, :] - markers[:, None, :], axis=2)
    indices = dists.argmin(axis=1)
    d_min   = dists.min(axis=1)

    print(f"  [Markers] textile vertex count {len(world_pts)}; marker count {len(markers)}")
    for k, (idx, d) in enumerate(zip(indices, d_min)):
        p = world_pts[idx]
        print(f"    marker_{k:02d} {markers[k].round(4).tolist()}"
              f" → vertex {idx:>5}  pos={p.round(4).tolist()}  dist={d * M_TO_MM:.2f} mm")
    if len(set(indices.tolist())) < len(indices):
        carb.log_warn("Multiple markers matched the same vertex; check marker placement or mesh resolution.")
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
        mesh = UsdGeom.Mesh(prim)
        pts  = mesh.GetPointsAttr().Get()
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
        carb.log_warn(f"record.assets={record_assets} does not include 'markers'; C-12 still records markers.")

    markers_m: List[List[float]] = config["markers"]["translation"]

    print("=" * 60)
    print(f"  USD      : {usd_path}")
    print(f"  JSON     : {json_path}")
    print(f"  Task     : {task_name}  (deformable surface textile, double-rod stretching)")
    print(f"  Material : {mat_name}  (bound to textile on)")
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

    print("\n[4/6] Load rod_move motion data …")
    vx, vy, vz, data_fps = compute_rod_velocities(motion_path)
    steps_per_frame = max(1, round(1.0 / (data_fps * physics_dt)))

    print("\n[5/6] Initialize physics and locate markers …")


    vertex_indices, match_dists = find_marker_vertices(stage, TEXTILE_SIM_MESH, markers_m)
    recorder = MarkerRecorder(
        sim_mesh_path=TEXTILE_SIM_MESH,
        vertex_indices=vertex_indices,
        match_dist_m=match_dists,
        channels=channels,
        fps=record_fps,
        sim_dt=physics_dt,
    )
    recorder.record_initial(stage)
    world.reset()
    print("\n[6/6] Start simulation …")
    rod_move_prim = stage.GetPrimAtPath(ASSET_PRIM["rod_move"])
    rod_move_pos  = np.asarray(task_cfg["translation"]["rod_move"], dtype=np.float64)

    total_steps  = len(vx) * steps_per_frame
    log_interval = max(1, total_steps // 10)
    step_global  = 0
    t0 = time.perf_counter()

    print(f"  rod_move drives: {len(vx)} segments × {steps_per_frame} steps/segments = {total_steps} steps")

    for i in range(len(vx)):
        v = np.array([vx[i], vy[i], vz[i]], dtype=np.float64)
        for _ in range(steps_per_frame):


            rod_move_pos += v * physics_dt
            set_translation(rod_move_prim, rod_move_pos.tolist())
            recorder.record_step(stage)
            world.step(render=False)
            if step_global % log_interval == 0 or step_global == total_steps - 1:
                elapsed = time.perf_counter() - t0
                eta     = (elapsed / max(step_global, 1)) * (total_steps - step_global)
                print(f"  {100.0 * step_global / total_steps:5.1f}%  "
                      f"seg {i:>4}/{len(vx)}  v=({v[0]:+.4f},{v[1]:+.4f},{v[2]:+.4f}) m/s  "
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
