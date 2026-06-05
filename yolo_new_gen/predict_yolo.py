import argparse
import os
import cv2
from ultralytics import YOLO
from pathlib import Path

from train_yolo import resolve_device

def predict():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--output", type=str, default="predictions")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--render-size", type=int, default=512)
    args = parser.parse_args()
    device = resolve_device(args.device)

    model = YOLO(args.model)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Predicting with Upscale (untuk label jelas) on {device}...")
    
    # Ambil daftar gambar
    image_files = list(Path(args.source).glob("*.png")) + list(Path(args.source).glob("*.jpg"))
    
    for img_path in image_files:
        results = model.predict(
            source=str(img_path),
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            device=device,
            verbose=False,
        )
        
        # Baca gambar asli
        img = cv2.imread(str(img_path))
        
        # Upscale the small SAR patch for readable visual inspection.
        img_h, img_w = img.shape[:2]
        img_large = cv2.resize(img, (args.render_size, args.render_size), interpolation=cv2.INTER_NEAREST)
        scale_x = args.render_size / img_w
        scale_y = args.render_size / img_h
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                # Ambil koordinat dan skala ke 512
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1*scale_x), int(y1*scale_y), int(x2*scale_x), int(y2*scale_y)
                
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = f"{model.names[cls]} {conf:.2f}"
                
                # Gambar Kotak
                cv2.rectangle(img_large, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Gambar Label (Teks Putih dengan Background Hitam agar kontras)
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.6
                thickness = 1
                (w, h), _ = cv2.getTextSize(label, font, font_scale, thickness)
                pad = 4
                label_h = h + (pad * 2)
                label_w = w + (pad * 2)
                label_x1 = max(0, min(x1, args.render_size - label_w))
                if y1 - label_h >= 0:
                    label_y1 = y1 - label_h
                    text_y = y1 - pad
                else:
                    label_y1 = min(args.render_size - label_h, y2)
                    text_y = label_y1 + h + pad
                label_x2 = label_x1 + label_w
                label_y2 = label_y1 + label_h
                cv2.rectangle(img_large, (label_x1, label_y1), (label_x2, label_y2), (0, 0, 0), -1)
                cv2.putText(img_large, label, (label_x1 + pad, text_y), font, font_scale, (255, 255, 255), thickness)

        # Simpan hasil
        save_path = output_dir / img_path.name
        cv2.imwrite(str(save_path), img_large)

    print(f"\nSelesai! {len(image_files)} gambar dengan label besar disimpan di: {args.output}")

if __name__ == "__main__":
    predict()
