import subprocess
import pandas as pd
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent

def run_compare():
    # Daftar eksperimen YOLOv12 yang ingin dicoba: (variant, epochs)
    variants = ["n", "s", "m", "x", "l"]
    epochs_list = [50, 100, 150, 200]
    experiments = [(variant, epochs) for variant in variants for epochs in epochs_list]
    
    results = []
    dataset_yaml = SCRIPT_DIR / "dataset_yolo_det_128_4class_vv_vh" / "data.yaml"
    
    if not os.path.exists(dataset_yaml):
        print(f"Error: {dataset_yaml} tidak ditemukan! Jalankan prepare_data.py dulu.")
        return

    for variant, epochs in experiments:
        exp_name = f"YOLOV12{variant.upper()}_128_E{epochs}_B16_4class_vv_vh"
        print(f"\n>>> Menjalankan Eksperimen: YOLOv12 {variant} epoch {epochs}...")
        
        cmd = [
            sys.executable, str(SCRIPT_DIR / "train_yolo.py"),
            "--version", "12",
            "--variant", variant,
            "--task", "detect",
            "--data", str(dataset_yaml),
            "--epochs", str(epochs),
            "--batch", "16",
            "--imgsz", "128",
            "--output", str(PROJECT_ROOT / "runs" / "detect" / exp_name),
        ]
        
        try:
            subprocess.run(cmd, check=True)
            
            # Cari file results.csv hasil training ultralytics
            run_dir = PROJECT_ROOT / "runs" / "detect" / exp_name
            csv_path = run_dir / "results.csv"
            
            if csv_path.exists():
                df_results = pd.read_csv(csv_path)
                # Ambil baris terakhir (epoch terakhir)
                last_metrics = df_results.iloc[-1]
                
                results.append({
                    "Model": f"YOLOv12{variant}",
                    "Epochs": epochs,
                    "mAP50": last_metrics.get("metrics/mAP50(B)", 0),
                    "Precision": last_metrics.get("metrics/precision(B)", 0),
                    "Recall": last_metrics.get("metrics/recall(B)", 0),
                    "Fitness": last_metrics.get("fitness", 0)
                })
                print(f"Selesai: {exp_name} tercatat.")
            else:
                print(f"Warning: File hasil {csv_path} tidak ditemukan.")
                
        except Exception as e:
            print(f"Gagal menjalankan {exp_name}: {e}")

    # Simpan ringkasan
    if results:
        summary_df = pd.DataFrame(results)
        summary_df.to_csv("summary_comparison.csv", index=False)
        print("\n--- RINGKASAN HASIL ---")
        print(summary_df)
        print("\nHasil disimpan di: summary_comparison.csv")

if __name__ == "__main__":
    run_compare()
