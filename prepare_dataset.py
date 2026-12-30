"""
LAMPIRAN A. Skrip penyusunan dataset Depth-NeRF.

Rekonstruksi berdasarkan transforms(1).json dan transforms.json
yang digunakan dalam proyek akhir. Parameter kamera sudah tersedia
pada JSON awal; skrip ini tidak mengonversi XML Metashape.
"""

import json
from pathlib import Path, PureWindowsPath

# 1. Konfigurasi lokasi data
# Sesuaikan lokasi berikut dengan folder pada komputer pengolahan.
PROJECT = Path(r"E:\AchyarRaizan\2depthnerfacto")
DATASET = PROJECT / "1_nerf_data"
INPUT_JSON = Path(r"E:\AchyarRaizan\1nerfacto\dataset\transforms(1).json")

EXPECTED_COUNT = 183
CAMERA_KEYS = ("camera_model", "fl_x", "fl_y", "cx", "cy", "w", "h")
DISTORTION_KEYS = ("k1", "k2", "k3", "k4", "p1", "p2")


def prepare_dataset(input_json, dataset):
    # 2. Membaca parameter intrinsik dan ekstrinsik kamera
    with input_json.open("r", encoding="utf-8") as file:
        source = json.load(file)

    if len(source["frames"]) != EXPECTED_COUNT:
        raise ValueError("Jumlah frame awal tidak sesuai (183 foto).")

    # Mempertahankan parameter global dari JSON awal.
    result = {key: source[key] for key in CAMERA_KEYS}
    result["frames"] = []
    result.update({key: source[key] for key in DISTORTION_KEYS})

    # 3. Mencocokkan RGB, pose kamera, dan depth map
    seen = set()
    for frame in source["frames"]:
        # Mengambil nama file dari path absolut asli Windows.
        filename = PureWindowsPath(frame["file_path"]).name
        stem = Path(filename).stem

        if stem.casefold() in seen:
            raise ValueError(f"Nama frame duplikat: {filename}")
        seen.add(stem.casefold())

        image_path = Path("images") / filename
        depth_path = Path("depth") / (stem + ".tif")

        # Memastikan setiap pasangan file tersedia.
        for relative_path in (image_path, depth_path):
            if not (dataset / relative_path).is_file():
                raise FileNotFoundError(dataset / relative_path)

        matrix = frame["transform_matrix"]
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError(f"Matriks kamera bukan 4 x 4: {filename}")

        # Menggunakan pose awal tanpa mengubah orientasi atau skala.
        result["frames"].append({
            "file_path": image_path.as_posix(),
            "transform_matrix": matrix,
            "depth_file_path": depth_path.as_posix()
        })

    # 4. Menyimpan dataset akhir tanpa menimpa file historis
    output_json = dataset / "transforms.json"
    with output_json.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    # 5. Pemeriksaan jumlah data
    depth_count = sum(
        "depth_file_path" in frame for frame in result["frames"]
    )
    print("Jumlah foto RGB       :", len(result["frames"]))
    print("Jumlah pose kamera    :", len(result["frames"]))
    print("Jumlah depth maps     :", depth_count)
    print("Model kamera          :", result["camera_model"])
    print("Resolusi citra        :", result["w"], "x", result["h"])
    print("Dataset tersimpan di  :", output_json)

    return result


if __name__ == "__main__":
    prepare_dataset(INPUT_JSON, DATASET)
