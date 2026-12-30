
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
import open3d as o3d

OVERSAMPLE_TARGET = 360_000
BASE_TOL = 0.25
RNG_SEED = 2028
BASE_RAW = find_one("base_surface_crop_boundary_XYZ_noheader.csv")

# ------------------------------------------------------------------
# Base estimator used ONLY as an independent physical filter.
# TLS is NOT used.
# Linear interpolation inside; nearest-base fallback in narrow buffer.
# ------------------------------------------------------------------
print("\n1/5 Building base estimator...")
base = np.loadtxt(BASE_RAW, delimiter=",", dtype=np.float64)
base_lin = LinearNDInterpolator(base[:, :2], base[:, 2], fill_value=np.nan)
base_tree = cKDTree(base[:, :2])

def estimate_base(xy):
    zb = np.asarray(base_lin(xy), dtype=np.float64)
    miss = ~np.isfinite(zb)
    if miss.any():
        _, idx = base_tree.query(xy[miss], k=1)
        zb[miss] = base[idx, 2]
    return zb

legacy = o3d.geometry.TriangleMesh()
legacy.vertices = o3d.utility.Vector3dVector(np.asarray(main.vertices))
legacy.triangles = o3d.utility.Vector3iVector(np.asarray(main.faces))

scene = o3d.t.geometry.RaycastingScene()
scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))

ray_z0 = float(np.max(main.vertices[:, 2]) + 5.0)

# ------------------------------------------------------------------
# Irregular random XY + vertical ray casting.
# Keep only hits not lower than base - 0.25 m.
# ------------------------------------------------------------------
print("3/5 Ray-casting irregular XY and applying base physical filter...")
rng = np.random.default_rng(RNG_SEED)
minx, miny, maxx, maxy = buffer_poly.bounds

xy_parts = []
z_parts = []
zb_parts = []

accepted = 0
generated = 0
rejected_below = 0
ray_misses = 0

BATCH = 120_000

while accepted < OVERSAMPLE_TARGET:
    x = rng.uniform(minx, maxx, BATCH)
    y = rng.uniform(miny, maxy, BATCH)
    cand = np.c_[x, y]

    inside = buffer_path.contains_points(cand, radius=1e-9)
    cand = cand[inside]
    if len(cand) == 0:
        continue

    rays = np.zeros((len(cand), 6), dtype=np.float32)
    rays[:, 0] = cand[:, 0]
    rays[:, 1] = cand[:, 1]
    rays[:, 2] = ray_z0
    rays[:, 5] = -1.0

    ans = scene.cast_rays(o3d.core.Tensor(rays))
    t = ans["t_hit"].numpy().astype(np.float64)
    hit = np.isfinite(t)

    ray_misses += int((~hit).sum())

    if hit.any():
        xyh = cand[hit]
        zh = ray_z0 - t[hit]
        zbh = estimate_base(xyh)

        physical = zh >= (zbh - BASE_TOL)
        rejected_below += int((~physical).sum())

        xyh = xyh[physical]
        zh = zh[physical]
        zbh = zbh[physical]

        need = OVERSAMPLE_TARGET - accepted
        if len(zh) > need:
            take = rng.choice(len(zh), size=need, replace=False)
            xyh = xyh[take]
            zh = zh[take]
            zbh = zbh[take]

        xy_parts.append(xyh)
        z_parts.append(zh)
        zb_parts.append(zbh)
        accepted += len(zh)

    generated += BATCH
    print(
        f"   accepted={accepted:,}/{OVERSAMPLE_TARGET:,} "
        f"| generated={generated:,} "
        f"| rejected_below={rejected_below:,}"
    )

xy = np.vstack(xy_parts)
z = np.concatenate(z_parts)
zb = np.concatenate(zb_parts)

print("   Raw accepted Z min/max:", float(z.min()), float(z.max()))
print("   Raw height above base min/max:",
      float((z-zb).min()), float((z-zb).max()))

