import argparse
import subprocess
import sys
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", type=str, default="12", choices=["12"])
    parser.add_argument("--variant", type=str, default="n", choices=["n", "s", "m", "x", "l"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=64)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data", type=str, default="dataset_yolo_det_128_4class_vv_vh/data.yaml")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = script_dir / data_path
    if not data_path.exists():
        raise SystemExit(
            f"Detection dataset config not found: {data_path}\n"
            "Pakai --data <path-ke-data.yaml> untuk dataset lain."
        )

    cmd = [
        sys.executable,
        str(script_dir / "train_yolo.py"),
        "--task",
        "detect",
        "--data",
        str(data_path),
        "--version",
        args.version,
        "--variant",
        args.variant,
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
        "--imgsz",
        str(args.imgsz),
        "--device",
        args.device,
    ]
    print(f"Running Detection: {' '.join(cmd)}")
    subprocess.run(cmd, check=True, cwd=script_dir)

if __name__ == "__main__":
    main()
