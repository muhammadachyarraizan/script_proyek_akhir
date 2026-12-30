
from pathlib import Path
import trimesh

ROOT = Path(r"E:\AchyarRaizan\2depthnerfacto")

def find_one(name):
    matches = list(ROOT.rglob(name))
    if not matches:
        raise FileNotFoundError(f"{name} tidak ditemukan di bawah {ROOT}")
    return sorted(matches, key=lambda p: (len(str(p)), str(p)))[0]

NERF_MESH = find_one("tsdf_mesh_CRS_local.ply")

# ------------------------------------------------------------------
# Full georeferenced NeRF mesh, largest connected component only
# ------------------------------------------------------------------
print("2/5 Loading NeRF mesh...")
mesh_tm = trimesh.load(NERF_MESH, process=False)
if isinstance(mesh_tm, trimesh.Scene):
    mesh_tm = trimesh.util.concatenate(tuple(mesh_tm.geometry.values()))

cc = sorted(
    mesh_tm.split(only_watertight=False),
    key=lambda m: len(m.faces),
    reverse=True
)
main = cc[0]

print("   Components:", len(cc))
print("   Main faces:", len(main.faces))
print("   Main vertices:", len(main.vertices))
print("   Main bounds:", main.bounds)

