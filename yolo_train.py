import argparse
import os
import sys
from pathlib import Path


def ensure_project_venv_python() -> None:
    if os.name != "nt":
        return

    project_python = (Path.cwd() / ".venv" / "Scripts" / "python.exe").resolve()
    current_python = Path(sys.executable).resolve()

    if project_python.exists() and current_python != project_python:
        raise RuntimeError(
            "Detected global Python interpreter. Run training with the project venv:\n"
            f'  "{project_python}" yolo_train.py --dataset-root dataset --model yolov8n.pt --epochs 50 --batch 16 --imgsz 640 --run-name fire_yolov8 --device auto'
        )


def main() -> None:
    ensure_project_venv_python()
    from yolo_pipeline.train_eval import generate_data_yaml, train_yolov8

    parser = argparse.ArgumentParser(description="Train YOLOv8 on fire detection dataset")
    parser.add_argument("--dataset-root", default="dataset", help="YOLO dataset root")
    parser.add_argument("--data-yaml", default="data.yaml", help="Path to generated data.yaml")
    parser.add_argument("--model", default="yolov8n.pt", choices=["yolov8n.pt", "yolov8s.pt"], help="Pretrained YOLO model")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--run-name", default="fire_yolov8", help="Run name")
    parser.add_argument("--device", default="auto", help="Training device: auto, 0, cuda:0, cpu")
    parser.add_argument("--workers", type=int, default=None, help="Dataloader workers (default: 0 on Windows, 8 on Linux/macOS)")
    args = parser.parse_args()

    data_yaml_path = generate_data_yaml(
        dataset_root=args.dataset_root,
        output_yaml=args.data_yaml,
        class_names=["fire"],
    )
    print(f"Generated data.yaml: {data_yaml_path}")

    train_yolov8(
        data_yaml=str(data_yaml_path),
        model_name=args.model,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        name=args.run_name,
        device=args.device,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
