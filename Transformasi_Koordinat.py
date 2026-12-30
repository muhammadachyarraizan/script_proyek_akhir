"""Lampiran C - Rekonstruksi skrip transformasi koordinat mesh Depth-NeRF.

Memulihkan koordinat internal Nerfstudio, mengestimasi similaritas
berdasarkan pusat kamera, dan menyimpan mesh pada koordinat CRS lokal.
Bukan salinan skrip historis; gunakan data asli untuk reproduksi.

Input:
  transforms.json              : pose kamera sebelum normalisasi
  dataparser_transforms.json   : transform dan scale dari pelatihan
  camera_centers_utm.csv       : name,Easting,Northing,Elevation
  tsdf_mesh.ply                : mesh dalam ruang internal Nerfstudio
Satuan koordinat referensi: meter, WGS 84 / UTM 48S (EPSG:32748).
"""

import argparse
import csv
import json
from pathlib import Path, PureWindowsPath

import numpy as np

ORIGIN = np.array([370000.0, 9581700.0, 50.0])
N_CAMERAS = 183


def camera_key(name):
    return PureWindowsPath(name).stem.casefold()


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


# 1. Membaca pusat kamera dari dataset dan hasil fotogrametri UAV.
def read_camera_pairs(dataset_path, reference_path):
    source = {}
    for frame in read_json(dataset_path)["frames"]:
        key = camera_key(frame["file_path"])
        pose = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if key in source or pose.shape != (4, 4):
            raise ValueError(f"Pose duplikat atau tidak valid: {key}")
        source[key] = pose[:3, 3]

    reference = {}
    with reference_path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            key = camera_key(row["name"])
            if key in reference:
                raise ValueError(f"Pusat kamera duplikat: {key}")
            reference[key] = np.array([
                float(row["Easting"]), float(row["Northing"]),
                float(row["Elevation"])
            ], dtype=np.float64)

    if len(source) != N_CAMERAS or not source.keys() <= reference.keys():
        raise ValueError("183 pasangan pusat kamera diperlukan.")

    keys = list(source)
    P = np.array([source[key] for key in keys])
    Q = np.array([reference[key] for key in keys])
    if not np.isfinite(P).all() or not np.isfinite(Q).all():
        raise ValueError("Koordinat pusat kamera tidak valid.")
    return P, Q


# 2. Membalik orientasi, translasi, dan skala dataparser.
def inverse_dataparser(vertices, parameters):
    T = np.asarray(parameters["transform"], dtype=np.float64)
    a = float(parameters["scale"])
    if T.shape == (3, 4):
        T = np.vstack((T, [0.0, 0.0, 0.0, 1.0]))
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.isfinite(a) or a <= 0
            or not np.allclose(T[3], [0, 0, 0, 1])):
        raise ValueError("Transformasi atau skala dataparser tidak valid.")

    # Nerfstudio: p_internal = a * (A @ p_awal + b).
    # Balik skala terlebih dahulu, kemudian balik transformasi.
    vertices_h = np.column_stack(
        (vertices / a, np.ones(len(vertices)))
    )
    return (vertices_h @ np.linalg.inv(T).T)[:, :3]


# 3. Estimasi tujuh parameter similaritas (Umeyama, 1991).
def estimate_similarity(P, Q):
    n = len(P)
    if P.shape != Q.shape or n < 3:
        raise ValueError("Diperlukan pasangan pusat kamera yang cukup.")

    p_mean, q_mean = P.mean(axis=0), Q.mean(axis=0)
    X, Y = P - p_mean, Q - q_mean
    if np.linalg.matrix_rank(X) < 2 or np.linalg.matrix_rank(Y) < 2:
        raise ValueError("Konfigurasi pusat kamera degenerat.")

    covariance = Y.T @ X / n
    U, singular_values, Vt = np.linalg.svd(covariance)
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[-1, -1] = -1.0

    R = U @ D @ Vt
    variance = np.sum(X ** 2) / n
    s = np.sum(singular_values * np.diag(D)) / variance
    t = q_mean - s * (R @ p_mean)

    if not np.isfinite(s) or s <= 0:
        raise ValueError("Faktor skala similaritas tidak valid.")
    return s, R, t


# 4. Transformasi koordinat awal menuju sistem koordinat global.
def apply_similarity(points, s, R, t):
    return s * (points @ R.T) + t


def main():
    import trimesh

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataparser", type=Path, required=True)
    parser.add_argument("--camera-centers", type=Path, required=True)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    # Pencocokan dan evaluasi pusat kamera.
    P, Q = read_camera_pairs(args.dataset, args.camera_centers)
    s, R, t = estimate_similarity(P, Q)
    residual = apply_similarity(P, s, R, t) - Q
    rmse_xyz = np.sqrt(np.mean(residual ** 2, axis=0))
    rmse_3d = np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))

    # Mesh TSDF harus masih berada dalam ruang internal Nerfstudio.
    mesh = trimesh.load(args.mesh, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Input harus berupa triangular mesh tunggal.")
    V_internal = np.asarray(mesh.vertices, dtype=np.float64)

    V_original = inverse_dataparser(
        V_internal, read_json(args.dataparser)
    )
    V_global = apply_similarity(V_original, s, R, t)

    # 5. Pengurangan titik asal lokal untuk menjaga presisi numerik.
    V_local = V_global - ORIGIN
    mesh.vertices = V_local

    # 6. Menyimpan mesh dan parameter transformasi.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = args.output_dir / "tsdf_mesh_CRS_local.ply"
    param_path = args.output_dir / "similarity_nerf_to_crs.json"
    if mesh_path.exists() or param_path.exists():
        raise FileExistsError("Gunakan direktori keluaran baru.")

    mesh.export(mesh_path)
    result = {
        "scale": float(s),
        "rotation": R.tolist(),
        "translation": t.tolist(),
        "source_space": "dataset_before_dataparser",
        "target_crs": "EPSG:32748",
        "local_origin": ORIGIN.tolist(),
        "camera_pairs": len(P),
        "rmse_xyz_m": rmse_xyz.tolist(),
        "rmse_3d_m": float(rmse_3d)
    }
    with param_path.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print("Pasangan kamera :", len(P))
    print("Faktor skala    :", s)
    print("Matriks rotasi  :\n", R)
    print("Translasi (m)   :", t)
    print("RMSE XYZ (m)    :", rmse_xyz)
    print("RMSE 3D (m)     :", rmse_3d)
    print("Jumlah vertices :", len(mesh.vertices))
    print("Jumlah faces    :", len(mesh.faces))
    print("Mesh lokal      :", mesh_path)


if __name__ == "__main__":
    main()
