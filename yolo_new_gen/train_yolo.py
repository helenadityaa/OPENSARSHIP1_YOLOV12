import argparse
from pathlib import Path


def resolve_device(requested_device):
    requested_device = str(requested_device or "auto").strip().lower()
    if requested_device in {"auto", ""}:
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    if requested_device == "cpu":
        return "cpu"

    try:
        import torch

        if not torch.cuda.is_available():
            print(
                f"WARNING: Requested CUDA device '{requested_device}', "
                "but torch.cuda.is_available() is False. Falling back to CPU."
            )
            return "cpu"
        if torch.cuda.device_count() == 0:
            print(f"WARNING: Requested CUDA device '{requested_device}', but no CUDA devices were found. Falling back to CPU.")
            return "cpu"
    except Exception:
        print(f"WARNING: Could not check CUDA for device '{requested_device}'. Falling back to CPU.")
        return "cpu"

    return requested_device


def train_yolo():
    parser = argparse.ArgumentParser(description="YOLOv12 Detection Training Script")
    parser.add_argument("--version", type=str, default="12", choices=["12"], help="Only YOLOv12 is supported in this repo.")
    parser.add_argument("--variant", type=str, default="s", choices=["n", "s", "m", "x", "l"])
    parser.add_argument("--task", type=str, default="detect")
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=64, help="YOLO training image size")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto", help="Use 'auto', 'cpu', or CUDA ids like '0'.")
    parser.add_argument("--output", type=str, default="runs/detect/yolo_result")
    parser.add_argument("--model", type=str, default="", help="Optional explicit YOLO checkpoint path/name, e.g. yolo12n.pt")
    parser.add_argument("--lr0", type=float, default=None, help="Optional initial learning rate override.")
    parser.add_argument("--lrf", type=float, default=None, help="Optional final learning-rate fraction override.")
    parser.add_argument("--cos-lr", action="store_true", help="Use cosine learning-rate schedule.")
    parser.add_argument("--patience", type=int, default=100, help="Early-stopping patience.")

    args = parser.parse_args()
    device = resolve_device(args.device)

    from ultralytics import YOLO

    if args.model:
        model_pt = args.model
    else:
        model_pt = f"yolo12{args.variant}{'-cls' if args.task == 'classify' else ''}.pt"

    print("\n--- Memulai Training YOLO ---")
    print(f"Epochs  : {args.epochs}")
    print(f"Data    : {args.data}")
    print(f"Image   : {args.imgsz}")
    print(f"Model   : {model_pt}")
    print(f"Device  : {device}")
    if args.lr0 is not None:
        print(f"LR0     : {args.lr0}")
    if args.lrf is not None:
        print(f"LRF     : {args.lrf}")
    print(f"Cos LR  : {args.cos_lr}")
    print(f"Output  : {args.output}")
    print(f"------------------------\n")

    model = YOLO(model_pt)
    
    # Path output mutlak agar tidak ada nesting
    output_path = Path(args.output).resolve()
    project_path = str(output_path.parent)
    folder_name = output_path.name

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=project_path,
        name=folder_name,
        exist_ok=True,
        plots=True,
        patience=args.patience,
        cos_lr=args.cos_lr,
        **({} if args.lr0 is None else {"lr0": args.lr0}),
        **({} if args.lrf is None else {"lrf": args.lrf}),
    )

if __name__ == "__main__":
    train_yolo()
