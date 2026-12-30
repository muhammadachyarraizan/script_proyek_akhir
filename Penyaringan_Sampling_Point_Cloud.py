
OUTDIR = ROOT / "22_surpac_native_irregular"
OUTDIR.mkdir(exist_ok=True)

TARGET_POINTS = 300_000
HIGH_SPIKE_THRESHOLD = 1.50
K_NEIGHBORS = 9
E0, N0, Z0 = 370000.0, 9581700.0, 50.0

# ------------------------------------------------------------------
# Conservative irregular high-spike filter using local XY neighbors.
# No grid is created.
# ------------------------------------------------------------------
print("4/5 Removing isolated high NeRF hits in irregular point cloud...")
tree = cKDTree(xy)
_, idx = tree.query(xy, k=K_NEIGHBORS)
local_med = np.median(z[idx], axis=1)

high = (z - local_med) > HIGH_SPIKE_THRESHOLD
print("   Isolated high points rejected:", int(high.sum()))

xy_clean = xy[~high]
z_clean = z[~high]
zb_clean = zb[~high]

if len(z_clean) < TARGET_POINTS:
    raise RuntimeError(
        f"Only {len(z_clean):,} points remain after filtering; "
        "increase OVERSAMPLE_TARGET."
    )

# Exact deterministic random downsample to 300k.
keep = rng.choice(len(z_clean), size=TARGET_POINTS, replace=False)
xy_final = xy_clean[keep]
z_final = z_clean[keep]
zb_final = zb_clean[keep]

local = np.c_[xy_final, z_final]
global_xyz = local.copy()
global_xyz[:, 0] += E0
global_xyz[:, 1] += N0
global_xyz[:, 2] += Z0

OUT = OUTDIR / "NeRF_irregular_raycast_physical_300k_global_EPSG32748.xyz"
np.savetxt(OUT, global_xyz, delimiter=",", fmt="%.3f")

print("\nFINAL NeRF irregular")
print("   Points:", len(global_xyz))
print("   X:", float(global_xyz[:,0].min()), float(global_xyz[:,0].max()))
print("   Y:", float(global_xyz[:,1].min()), float(global_xyz[:,1].max()))
print("   Z:", float(global_xyz[:,2].min()), float(global_xyz[:,2].max()))
print("   Height above base min/max:",
      float((z_final-zb_final).min()), float((z_final-zb_final).max()))

# ------------------------------------------------------------------
# Report
# ------------------------------------------------------------------
print("5/5 Saving report...")
report = OUTDIR / "nerf_irregular_physical_300k_report.txt"
with report.open("w", encoding="utf-8") as f:
    f.write("NERF IRREGULAR PHYSICAL SURFACE - 300k\n")
    f.write("=====================================\n")
    f.write(f"Source mesh: {NERF_MESH}\n")
    f.write(f"Main component faces: {len(main.faces)}\n")
    f.write(f"Target final points: {TARGET_POINTS}\n")
    f.write(f"Outward support buffer: {BUFFER_DIST:.3f} m\n")
    f.write(f"Physical lower tolerance: base - {BASE_TOL:.3f} m\n")
    f.write(f"High-spike threshold: {HIGH_SPIKE_THRESHOLD:.3f} m above local neighbor median\n")
    f.write(f"K neighbors: {K_NEIGHBORS}\n\n")

    f.write(f"Ray misses: {ray_misses}\n")
    f.write(f"Rejected below base tolerance: {rejected_below}\n")
    f.write(f"Rejected isolated high points: {int(high.sum())}\n\n")

    f.write(f"Final X: {global_xyz[:,0].min():.3f} to {global_xyz[:,0].max():.3f}\n")
    f.write(f"Final Y: {global_xyz[:,1].min():.3f} to {global_xyz[:,1].max():.3f}\n")
    f.write(f"Final Z: {global_xyz[:,2].min():.3f} to {global_xyz[:,2].max():.3f}\n")
    f.write(f"Final height above base: {(z_final-zb_final).min():.6f} to {(z_final-zb_final).max():.6f} m\n\n")

    f.write("Method note:\n")
    f.write("- XY positions are irregular random samples, NOT a common grid.\n")
    f.write("- Z is the first vertical-down intersection with the largest NeRF mesh component.\n")
    f.write("- Base surface is used only as an independent physical filter; TLS is NOT used.\n")
    f.write("- Points lower than base-0.25 m are rejected rather than clamped.\n")
    f.write("- Isolated high hits >1.5 m above the local irregular-neighbor median are rejected.\n")
    f.write("- No raster/common-grid resampling is applied.\n")

print("\nSELESAI")
print("Output:", OUT)
print("Report:", report)

