import argparse
import sys
from collections import Counter
from pathlib import Path
import shutil

import pandas as pd
import tifffile
from PIL import Image
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from labels import CLASS_NAMES, map_ship_class
from yolo_exp.bbox_utils import axis_aligned_bbox_local, bbox_to_yolo, sar_to_rgb_uint8


YOLO_IMAGE_SIZE = 64
DEFAULT_METADATA_PATH = PROJECT_ROOT / "new" / "metadata.csv"
DEFAULT_IMAGE_COLUMN = "patch"
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
POLARIZATION_CHOICES = ("vv-vh", "vv", "vh")
REQUIRED_YOLO_COLUMNS = [
    "category",
    "Elaborated_type",
    DEFAULT_IMAGE_COLUMN,
    "Center_x",
    "Center_y",
    "UpperLeft_x",
    "UpperLeft_y",
    "LowerRight_x",
    "LowerRight_y",
]


def find_image_source_dir(project_root, explicit_dir=None):
    candidates = []
    if explicit_dir:
        candidates.append(Path(explicit_dir).expanduser().resolve())
    candidates.extend(
        [
            project_root / "Patch",
            project_root / "new" / "Patch",
            project_root / "new" / "PATCH_CAL",
            project_root / "PATCH",
            project_root / "new" / "PATCH",
            project_root / "dataset" / "Patch",
        ]
    )
    for path in candidates:
        if path.exists() and path.is_dir():
            return path

    searched = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(f"SAR TIFF source folder not found. Searched:\n{searched}")


def print_distribution(title, labels):
    counter = Counter(int(label) for label in labels)
    print(title)
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_id} {class_name}: {counter[class_id]}")


def save_yolo_yaml(det_dir):
    dataset_root = Path(det_dir).resolve().as_posix()
    lines = [
        f'path: "{dataset_root}"',
        "train: train/images",
        "val: val/images",
        "test: test/images",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ]
    lines.extend(f"  {class_id}: {class_name}" for class_id, class_name in enumerate(CLASS_NAMES))
    (det_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def resize_rgb_image(img_rgb, imgsz):
    image = Image.fromarray(img_rgb)
    if image.size != (imgsz, imgsz):
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        image = image.resize((imgsz, imgsz), resampling)
    return image


def is_vv_vh_scene(row):
    return "_1SDV_" in str(row.get("scene", ""))


def select_polarization_image(img_tiff, polarization):
    if polarization == "vv-vh":
        return img_tiff

    channel_index = 0 if polarization == "vv" else 1
    if img_tiff.ndim != 3:
        raise ValueError(f"--polarization {polarization} needs a 2-channel TIFF, got shape {img_tiff.shape}")

    if img_tiff.shape[-1] > channel_index:
        return img_tiff[..., channel_index]

    if img_tiff.shape[0] > channel_index and img_tiff.shape[0] in (2, 3, 4):
        return img_tiff[channel_index, ...]

    raise ValueError(f"--polarization {polarization} needs channel index {channel_index}, got shape {img_tiff.shape}")


def prepare_data_clean(
    metadata_path,
    image_source_dir,
    det_dir,
    imgsz,
    image_column=DEFAULT_IMAGE_COLUMN,
    vv_vh_only=False,
    polarization="vv-vh",
):
    metadata_path = Path(metadata_path).resolve()
    image_source_dir = Path(image_source_dir).resolve()
    det_dir = Path(det_dir).resolve()

    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.csv not found: {metadata_path}")

    df = pd.read_csv(metadata_path)
    required_columns = [image_column if col == DEFAULT_IMAGE_COLUMN else col for col in REQUIRED_YOLO_COLUMNS]
    if vv_vh_only:
        required_columns.append("scene")
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise KeyError(
            "metadata.csv is missing required columns for YOLO labels/bboxes: "
            + ", ".join(missing_columns)
        )

    prepared_data = []
    dropped_label = 0
    dropped_polarization = 0
    missing_image = 0
    missing_patch = 0

    print("Preparing YOLO detection dataset")
    print(f"Metadata: {metadata_path}")
    print(f"SAR TIFF source: {image_source_dir}")
    print(f"Output dataset: {det_dir}")
    print(f"YOLO PNG image size: {imgsz}x{imgsz}")
    print(f"Polarization output: {polarization}")
    if vv_vh_only:
        print("VV/VH scene filter: enabled (keeps only scene names containing _1SDV_)")

    for _, row in df.iterrows():
        if vv_vh_only and not is_vv_vh_scene(row):
            dropped_polarization += 1
            continue

        label = map_ship_class(row)
        if label is None:
            dropped_label += 1
            continue

        patch_name = row.get(image_column, "")
        if pd.isna(patch_name) or str(patch_name).strip() == "":
            missing_patch += 1
            continue

        img_path = image_source_dir / str(patch_name)
        if not img_path.exists():
            missing_image += 1
            continue

        img_tiff = tifffile.imread(img_path)
        bbox_xyxy = axis_aligned_bbox_local(row, image_shape=img_tiff.shape, pad=None)
        yolo_coords = bbox_to_yolo(bbox_xyxy, image_shape=img_tiff.shape)

        prepared_data.append(
            {
                "img_path": img_path,
                "patch_name": str(patch_name),
                "label": int(label),
                "yolo_bbox": f"{label} {' '.join([f'{c:.6f}' for c in yolo_coords])}",
            }
        )

    df_filtered = pd.DataFrame(prepared_data)
    print(f"Rows dropped as non-VV/VH scenes: {dropped_polarization}")
    print(f"Rows dropped as non-target classes: {dropped_label}")
    print(f"Rows missing {image_column}: {missing_patch}")
    print(f"Rows with missing image files: {missing_image}")
    if df_filtered.empty:
        raise ValueError("No YOLO samples remain after label filtering and image lookup.")

    print_distribution("YOLO class distribution after filtering:", df_filtered["label"].tolist())
    class_counts = df_filtered["label"].value_counts()
    too_small = class_counts[class_counts < 2]
    if not too_small.empty:
        raise ValueError(
            "Cannot create stratified YOLO split because these classes have fewer than 2 samples: "
            + ", ".join(f"{CLASS_NAMES[int(class_id)]}={count}" for class_id, count in too_small.items())
        )

    train_df, holdout_df = train_test_split(
        df_filtered,
        test_size=VAL_RATIO + TEST_RATIO,
        stratify=df_filtered["label"],
        random_state=42,
    )
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify=holdout_df["label"],
        random_state=42,
    )
    print(f"YOLO split ratio: train={TRAIN_RATIO:.0%}, val={VAL_RATIO:.0%}, test={TEST_RATIO:.0%}")
    print_distribution("YOLO train class distribution:", train_df["label"].tolist())
    print_distribution("YOLO validation class distribution:", val_df["label"].tolist())
    print_distribution("YOLO test class distribution:", test_df["label"].tolist())

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        shutil.rmtree(det_dir / split_name, ignore_errors=True)
        (det_dir / split_name / "images").mkdir(parents=True, exist_ok=True)
        (det_dir / split_name / "labels").mkdir(parents=True, exist_ok=True)

        print(f"Writing {split_name} split ({len(split_df)} samples)...")
        for _, row in split_df.iterrows():
            img_tiff = tifffile.imread(row["img_path"])
            img_rgb = sar_to_rgb_uint8(select_polarization_image(img_tiff, polarization))
            new_name = Path(row["patch_name"]).with_suffix(".png").name
            resize_rgb_image(img_rgb, imgsz).save(det_dir / split_name / "images" / new_name)
            label_path = det_dir / split_name / "labels" / (Path(new_name).stem + ".txt")
            label_path.write_text(row["yolo_bbox"] + "\n", encoding="utf-8")

    save_yolo_yaml(det_dir)
    print(f"YOLO data.yaml written to: {det_dir / 'data.yaml'}")


def main():
    parser = argparse.ArgumentParser(description="Prepare YOLO detection data from SAR TIFF patches.")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--image-dir", type=Path, default=None, help="Source folder containing SAR TIFF patches")
    parser.add_argument("--image-column", type=str, default=DEFAULT_IMAGE_COLUMN, help="Metadata column containing TIFF file names")
    parser.add_argument("--output-dir", type=Path, default=SCRIPT_DIR / "dataset_yolo_det")
    parser.add_argument("--imgsz", type=int, default=YOLO_IMAGE_SIZE, help="Output PNG size for YOLO training")
    parser.add_argument("--vv-vh-only", action="store_true", help="Keep only Sentinel-1 1SDV scenes, which are VV/VH.")
    parser.add_argument(
        "--polarization",
        choices=POLARIZATION_CHOICES,
        default="vv-vh",
        help="Use both channels as RGB red/green, or export only VV/channel 0 or VH/channel 1.",
    )
    args = parser.parse_args()

    image_source_dir = find_image_source_dir(PROJECT_ROOT, args.image_dir)
    prepare_data_clean(
        args.metadata,
        image_source_dir,
        args.output_dir,
        args.imgsz,
        args.image_column,
        args.vv_vh_only,
        args.polarization,
    )


if __name__ == "__main__":
    main()
