# OpenSARShip 2 YOLOv12 Ship Detection

Repository ini berisi pipeline YOLOv12 untuk deteksi kapal pada citra SAR OpenSARShip 2. Dataset dibuat dari metadata OpenSARShip 2 dan patch TIFF dual-channel VV/VH, lalu dipetakan menjadi 4 kelas:

| ID | Kelas |
|---:|---|
| 0 | Bulk Carrier |
| 1 | Container Ship |
| 2 | Fishing |
| 3 | Tanker |

Pipeline ini tidak memakai kolom GFW. Mapping kelas hanya memakai `category` dan `Elaborated_type` dari metadata OpenSARShip 2.

## Struktur Project

```text
.
|-- labels.py                         # Mapping kelas OpenSARShip 2
|-- requirements.txt                  # Dependency YOLO dan preprocessing
|-- yolo_exp/
|   |-- __init__.py
|   `-- bbox_utils.py                 # Helper bounding box dan konversi YOLO
|-- yolo_new_gen/
|   |-- __init__.py
|   |-- prepare_data.py               # Membuat dataset YOLO detection
|   |-- train_yolo.py                 # Script training YOLOv12
|   |-- train_yolo_det.py             # Wrapper training detection
|   |-- predict_yolo.py               # Prediksi dan visualisasi YOLO
|   `-- compare_experiments.py        # Training semua varian/epoch
`-- new/
    |-- metadata.csv                  # Metadata lokal, tidak ikut Git
    `-- PATCH_CAL/                    # Patch TIFF lokal, tidak ikut Git
```

File besar seperti metadata lokal, patch TIFF, dataset hasil prepare, output training, prediksi, dan weight `.pt` di-ignore oleh `.gitignore`.

## Instalasi

Disarankan menggunakan virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Prepare Dataset

Command ini membuat dataset YOLO 4 kelas dari patch VV/VH dan split stratified 70% train, 15% validation, 15% test.

```powershell
Set-Location "E:\FILEALE\OPENSARSHIP2-main\GFWRUNYOLO-main"

python yolo_new_gen\prepare_data.py `
  --metadata new\metadata.csv `
  --image-dir new\PATCH_CAL `
  --image-column patch_cal `
  --output-dir yolo_new_gen\dataset_yolo_det_128_4class_vv_vh `
  --imgsz 128 `
  --vv-vh-only `
  --polarization vv-vh
```

Output utama:

```text
yolo_new_gen/dataset_yolo_det_128_4class_vv_vh/
|-- data.yaml
|-- train/
|   |-- images/
|   `-- labels/
|-- val/
|   |-- images/
|   `-- labels/
`-- test/
    |-- images/
    `-- labels/
```

Opsi polarisasi:

```powershell
--polarization vv-vh
--polarization vv
--polarization vh
```

## Training Satu Model

Contoh training YOLOv12-N 50 epoch:

```powershell
python yolo_new_gen\train_yolo.py `
  --version 12 `
  --variant n `
  --task detect `
  --data yolo_new_gen\dataset_yolo_det_128_4class_vv_vh\data.yaml `
  --epochs 50 `
  --imgsz 128 `
  --batch 16 `
  --device auto `
  --output runs\detect\YOLOV12N_128_E50_B16_4class_vv_vh
```

Varian yang tersedia:

```text
n, s, m, x, l
```

Epoch eksperimen yang dipakai:

```text
50, 100, 150, 200
```

Jika varian besar seperti X atau L kehabisan GPU memory, turunkan batch ke 8 atau 4.

## Training Semua Eksperimen

```powershell
python yolo_new_gen\compare_experiments.py
```

Script ini menjalankan YOLOv12 N, S, M, X, L untuk epoch 50, 100, 150, dan 200 memakai dataset `dataset_yolo_det_128_4class_vv_vh`.

## Prediksi

Contoh prediksi memakai model YOLOv12-N 50 epoch:

```powershell
python yolo_new_gen\predict_yolo.py `
  --model runs\detect\YOLOV12N_128_E50_B16_4class_vv_vh\weights\best.pt `
  --source yolo_new_gen\dataset_yolo_det_128_4class_vv_vh\test\images `
  --conf 0.25 `
  --device auto `
  --output predictions\YOLOV12N_128_E50_B16_4class_vv_vh
```

Output prediksi disimpan sebagai gambar dengan bounding box dan label kelas.
