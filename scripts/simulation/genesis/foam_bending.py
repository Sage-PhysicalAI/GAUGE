
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import genesis as gs


task = "default"
material = "hard"
trial = "1"

CONFIG = {
    "json": "../../../metadata/deformable/foam bending.json",
    "output": f"../../../results/genesis/foam bending/{material}/{task}/{trial}.json",
    "driving_data": f"../../../data/deformable/foam bending/json/{material}/{trial}.json",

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


def get_marker_particle_indices(entity, marker_positions, tol=MARKER_MATCH_TOL):
    particles = to_numpy(entity.get_particles_pos())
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
        print("[Marker] warning: two or more markers resolved to the same particle")

    print(f"[Marker] matched {len(indices)} markers to particles (tol={tol * 1000:.2f} mm)")
    return indices, distances


class MarkerRecorder:

    def __init__(self, entity, particle_indices: List[int], match_distances: List[float],
                 channels: List[str], fps: float, sim_dt: float) -> None:
        self.entity = entity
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
        particles = to_numpy(self.entity.get_particles_pos())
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
    fps = 900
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

    print(f"[foam bending] record: {record_assets} @ {record_fps} Hz, dim={record_dim} -> channels={channels}")
    print(f"[foam bending] output: {_resolve_path(record_output).as_posix()}")

    scene = gs.Scene(
        sim_options = gs.options.SimOptions(
            dt = 1/fps,
            substeps = 20,
            ),
        rigid_options = gs.options.RigidOptions(
            constraint_solver = gs.constraint_solver.Newton,
            ),
        mpm_options=gs.options.MPMOptions(
            particle_size = 0.0035,
            grid_density = 142.86,
            lower_bound=(
                json_data['tasks'][task]['translation']['foam'][0] - 0.15,
                json_data['tasks'][task]['translation']['base-1'][1] - 0.15,
                json_data['tasks'][task]['translation']['foam'][2] - 0.15,
            ),
            upper_bound=(
                json_data['tasks'][task]['translation']['foam'][0] + 0.15,
                json_data['tasks'][task]['translation']['base-2'][1] + 0.15,
                json_data['tasks'][task]['translation']['foam'][2] + 0.15,
            ),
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

    bases = []
    for i in range(2):
        base = scene.add_entity(
            gs.morphs.Mesh(
                file=_resolve_path(json_data['assets'][f'base-{i+1}']['model'], base_dir=file_path.parent).as_posix(),
                pos = tuple(json_data['tasks'][task]['translation'][f'base-{i+1}']),
                euler = tuple(json_data['tasks'][task]['orientation'][f'base-{i+1}']),
                fixed = json_data['tasks'][task]['fixed'][f'base-{i+1}'],
                ),
            material = gs.materials.Rigid(
                friction = json_data['assets'][f'base-{i+1}']['material']['plastic']['friction'],
                needs_coup = True,
                coup_friction = json_data['assets'][f'base-{i+1}']['material']['plastic']['friction'],
                ),
            )
        bases.append(base)

    cube = scene.add_entity(
        gs.morphs.Mesh(
            file=_resolve_path(json_data['assets']['cube']['model'], base_dir=file_path.parent).as_posix(),
            pos = tuple(json_data['tasks'][task]['translation']['cube']),
            euler = tuple(json_data['tasks'][task]['orientation']['cube']),
            fixed = json_data['tasks'][task]['fixed']['cube'],
            ),
        material = gs.materials.Rigid(
            friction = json_data['assets']['cube']['material']['plastic']['friction'],
            needs_coup = True,
            coup_friction = json_data['assets']['cube']['material']['plastic']['friction'],
            gravity_compensation = 1
            ),
        )


    foam = scene.add_entity(
        gs.morphs.Mesh(
            file=_resolve_path(json_data['assets']['foam']['model'], base_dir=file_path.parent).as_posix(),
            pos = tuple(json_data['tasks'][task]['translation']['foam']),
            euler = tuple(json_data['tasks'][task]['orientation']['foam']),
            ),
        material = gs.materials.MPM.Elastic(
            E = json_data['assets']['foam']['material'][material]['young'],
            nu = json_data['assets']['foam']['material'][material]['poisson'],
            rho = json_data['assets']['foam']['material'][material]['density'],
            sampler = 'regular'
            ),
        surface=gs.surfaces.Default(
            color=(1.0, 1.0, 1.0, 1.0),
            vis_mode = 'particle'
        )
        )


    scene.build()
    for i in range(2):
        bases[i].set_mass(json_data['assets'][f'base-{i+1}']['material']['plastic']['mass'])
    cube.set_mass(1000000)

    foam_pos = json_data['tasks'][task]['translation']['foam']
    tol = 0.015
    idx_bottom = foam.get_particles_in_bbox(
        (foam_pos[0]-0.026, foam_pos[1]-0.100-tol, foam_pos[2]-0.026),
        (foam_pos[0]+0.026, foam_pos[1]-0.100+tol, foam_pos[2]+0.026),
    )
    foam.set_particle_constraints(
        particles_mask = idx_bottom,
        link_idx = bases[0].base_link_idx,
        stiffness = 50
    )
    idx_top = foam.get_particles_in_bbox(
        (foam_pos[0]-0.026, foam_pos[1]+0.100-tol, foam_pos[2]-0.026),
        (foam_pos[0]+0.026, foam_pos[1]+0.100+tol, foam_pos[2]+0.026),
    )
    foam.set_particle_constraints(
        particles_mask = idx_top,
        link_idx = bases[1].base_link_idx,
        stiffness = 50
    )


    recorder = None
    if record_markers:
        marker_positions = json_data['markers']['translation']
        marker_indices, marker_distances = get_marker_particle_indices(foam, marker_positions)
        recorder = MarkerRecorder(
            entity=foam,
            particle_indices=marker_indices,
            match_distances=marker_distances,
            channels=channels,
            fps=record_fps,
            sim_dt=1/fps,
            )
        recorder.record_initial()

    with open(_resolve_path(CONFIG["driving_data"]), 'r', encoding='utf-8') as f:
        data = json.load(f)
        z = data['cube']['z']
        data_fps = data['FPS']
        vz = [(z[m]-z[m-1])/1000*data_fps for m in range(1, len(z))]

    for i in range(len(vz)):
        for j in range(int(fps/data_fps)):
            cube.set_dofs_velocity([0, 0, vz[i], 0.0, 0.0, 0], dofs_idx_local=[0, 1, 2, 3, 4, 5])
            scene.step()
            if recorder is not None:
                recorder.record_step()

    if recorder is not None:
        recorder.save(record_output)

if __name__ == "__main__":
    main()
