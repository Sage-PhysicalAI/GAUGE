
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import genesis as gs


task = "default"
material = "leather"
data_material = {
    "oxford": "Oxford fabric", "leather": "synthetic leather", "nylon": "nylon taslan",
    "cotton": "rayon", "satin": "satin", "suit": "uniform cloth",
}.get(material, material)
trial = "1"

CONFIG = {
    "json": "../../../metadata/textile/textile stretching.json",
    "output": f"../../../results/genesis/textile stretching/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/textile/textile stretching/json/{data_material}/{trial}.json",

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
    "translation": ["x", "y", "z"],
    "x": ["x"], "y": ["y"], "z": ["z"],
}

M_TO_MM = 1_000.0
MARKER_MATCH_TOL = 1e-2


def resolve_channels(dim_list: List[str]) -> List[str]:
    seen = set()
    channels: List[str] = []
    for d in dim_list:
        for ch in DIM_TO_CHANNELS.get(d, []):
            if ch not in seen:
                seen.add(ch)
                channels.append(ch)
    if not channels:
        raise ValueError(
            f"record.dim {dim_list!r} resolved to no valid channels. Markers only "
            f"support 'translation', or bare channel names x/y/z."
        )
    return channels


def get_cloth_all_edges(cloth, tol=1e-3):
    particles = cloth.get_particles_pos().cpu().numpy()
    x_coords = particles[:, 0]
    y_coords = particles[:, 1]
    z_coords = particles[:, 2]
    x_min = x_coords.min()
    x_max = x_coords.max()
    y_min = y_coords.min()
    y_max = y_coords.max()
    z_min = z_coords.min()
    z_max = z_coords.max()


    x_edge_low = np.where(np.abs(x_coords - x_min) < tol)[0].tolist()
    x_edge_high = np.where(np.abs(x_coords - x_max) < tol)[0].tolist()
    y_edge_low = np.where(np.abs(y_coords - y_min) < tol)[0].tolist()
    y_edge_high = np.where(np.abs(y_coords - y_max) < tol)[0].tolist()
    z_edge_low = np.where(np.abs(z_coords - z_min) < tol)[0].tolist()
    z_edge_high = np.where(np.abs(z_coords - z_max) < tol)[0].tolist()

    return {
        "x_low": x_edge_low,
        "x_high": x_edge_high,
        "y_low": y_edge_low,
        "y_high": y_edge_high,
        "z_low": z_edge_low,
        "z_high": z_edge_high,
    }


def get_marker_particle_indices(cloth, marker_positions, tol=MARKER_MATCH_TOL):
    particles = to_numpy(cloth.get_particles_pos())
    targets = np.asarray(marker_positions, dtype=float)

    indices: List[int] = []
    distances: List[float] = []
    for i, target in enumerate(targets):
        dists = np.linalg.norm(particles - target[None, :], axis=1)
        idx = int(np.argmin(dists))
        min_dist = float(dists[idx])
        if min_dist > tol:
            print(f"[Marker] warning: marker {i} nearest particle is "
                  f"{min_dist * 1000:.2f} mm away (tol={tol * 1000:.2f} mm)")
        indices.append(idx)
        distances.append(min_dist)

    if len(set(indices)) != len(indices):
        print("[Marker] warning: two or more markers resolved to the same cloth particle")

    print(f"[Marker] matched {len(indices)} markers to cloth particles (tol={tol * 1000:.2f} mm)")
    return indices, distances


class MarkerRecorder:

    def __init__(self, cloth, particle_indices: List[int], match_distances: List[float],
                 channels: List[str], fps: float, sim_dt: float) -> None:
        self.cloth = cloth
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

    def _sample(self) -> None:
        particles = to_numpy(self.cloth.get_particles_pos())
        pts_mm = particles[self.particle_indices] * M_TO_MM
        col = {"x": pts_mm[:, 0], "y": pts_mm[:, 1], "z": pts_mm[:, 2]}
        for i, name in enumerate(self.marker_names):
            buf = self._buf[name]
            for ch in self.channels:
                buf[ch].append(round(float(col[ch][i]), 6))

    def record_initial(self) -> None:
        self._sample()

    def record_step(self) -> None:
        self._step += 1
        if self._step % self._step_interval != 0:
            return
        self._sample()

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
        print(f"[MarkerRecorder] Saved -> {resolved.as_posix()}")
        print(f"  {len(self.marker_names)} markers x {n_frames} samples, channels={self.channels}")


def main():
    fps = 180
    file_path = _resolve_path(CONFIG["json"])
    task = CONFIG["task"]
    material = CONFIG["material"]
    with open(file_path, 'r', encoding='utf-8') as f:
        json_data = json.load(f)


    rec_cfg = json_data['tasks'][task].get('record', {})
    record_assets = list(rec_cfg.get('assets', ['markers']))
    record_fps = float(rec_cfg.get('fps', 30))
    record_dim = list(rec_cfg.get('dim', ['x', 'y', 'z']))
    channels = resolve_channels(record_dim)
    record_markers = 'markers' in record_assets
    record_output = CONFIG["output"]

    print(f"[textile stretching] record: {record_assets} @ {record_fps} Hz, dim={record_dim} -> channels={channels}")
    print(f"[textile stretching] output: {_resolve_path(record_output).as_posix()}")

    scene = gs.Scene(
        sim_options = gs.options.SimOptions(
            dt = 1/fps,
            substeps = 10,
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

    frame = scene.add_entity(
        gs.morphs.Mesh(
            file=_resolve_path(json_data['assets']['frame']['model'], base_dir=file_path.parent).as_posix(),
            pos = tuple(json_data['tasks'][task]['translation']['frame']),
            euler = tuple(json_data['tasks'][task]['orientation']['frame']),
            fixed = json_data['tasks'][task]['fixed']['frame'],
            convexify = False,
            collision = False
            ),
        material = gs.materials.Rigid(
            friction = json_data['assets']['frame']['material']['wood']['friction'],
            needs_coup = True,
            coup_friction = json_data['assets']['frame']['material']['wood']['friction'],
            coup_restitution = json_data['assets']['frame']['material']['wood']['restitution'],
            ),
        )

    rod = scene.add_entity(
        gs.morphs.Mesh(
            file=_resolve_path(json_data['assets']['rod']['model'], base_dir=file_path.parent).as_posix(),
            pos = tuple(json_data['tasks'][task]['translation']['rod']),
            euler = tuple(json_data['tasks'][task]['orientation']['rod']),
            fixed = json_data['tasks'][task]['fixed']['rod'],
            ),
        material = gs.materials.Rigid(
            friction = json_data['assets']['rod']['material']['wood']['friction'],
            needs_coup = True,
            coup_friction = json_data['assets']['rod']['material']['wood']['friction'],
            coup_restitution = json_data['assets']['rod']['material']['wood']['restitution'],
            gravity_compensation = 1
            )
        )


    _mat_cfg = json_data['assets']['textile']['material'][material]
    _K_s = float(_mat_cfg['stretch stiffness'])
    _k_theta = float(_mat_cfg['bend stiffness'])
    if _K_s <= 0.0 or _k_theta <= 0.0:
        raise ValueError(
            f"textile 材质 '{material}': stretch/bend stiffness 必须为正，"
            f"收到 stretch={_K_s}, bend={_k_theta}"
        )
    _stretch_compliance = 1.0 / _K_s
    _bending_compliance = 1.0 / _k_theta
    print(
        f"[PBD] '{material}': K_s={_K_s:.3f} N/m -> stretch_compliance={_stretch_compliance:.6e} m/N | "
        f"k_theta={_k_theta:.6e} N*m/rad -> bending_compliance={_bending_compliance:.6e} rad/N"
    )

    cloth = scene.add_entity(
        gs.morphs.Mesh(
            file=_resolve_path(json_data['assets']['textile']['model'], base_dir=file_path.parent).as_posix(),
            pos = tuple(json_data['tasks'][task]['translation']['textile']),
            euler = tuple(json_data['tasks'][task]['orientation']['textile']),
            ),
        material = gs.materials.PBD.Cloth(
            rho = json_data['assets']['textile']['material'][material]['density'],
            static_friction = json_data['assets']['textile']['material'][material]['friction'],
            kinetic_friction = json_data['assets']['textile']['material'][material]['friction'],
            stretch_compliance = _stretch_compliance,
            bending_compliance = _bending_compliance,
            ),
        )


    scene.build()
    rod.set_mass(1000000)
    frame.set_mass(json_data['assets']['frame']['material']['wood']['mass'])
    edge_info = get_cloth_all_edges(cloth)
    cloth.fix_particles_to_link(
        frame.base_link_idx,
        particles_idx_local = list(set(edge_info['y_low'] + edge_info['y_high']+edge_info['z_low'] + edge_info['z_high'])),
        )


    recorder = None
    if record_markers:
        marker_positions = json_data['markers']['translation']
        marker_indices, marker_distances = get_marker_particle_indices(cloth, marker_positions)
        recorder = MarkerRecorder(
            cloth=cloth,
            particle_indices=marker_indices,
            match_distances=marker_distances,
            channels=channels,
            fps=record_fps,
            sim_dt=1/fps,
            )
        recorder.record_initial()

    with open(_resolve_path(CONFIG["driving_data"]), 'r', encoding='utf-8') as f:
        data = json.load(f)
        x = data['rod']['x']
        y = data['rod']['y']
        z = data['rod']['z']
        data_fps = data['FPS']
        vx = [(x[m]-x[m-1])/1000*data_fps for m in range(1, len(x))]
        vy = [(y[m]-y[m-1])/1000*data_fps for m in range(1, len(y))]
        vz = [(z[m]-z[m-1])/1000*data_fps for m in range(1, len(z))]
    for i in range(len(vx)):
        for j in range(int(fps/data_fps)):
            rod.set_dofs_velocity([vx[i], vy[i], vz[i], 0.0, 0.0, 0.0], dofs_idx_local=[0, 1, 2, 3, 4, 5])
            scene.step()
            if recorder is not None:
                recorder.record_step()

    if recorder is not None:
        recorder.save(record_output)

if __name__ == "__main__":
    main()
