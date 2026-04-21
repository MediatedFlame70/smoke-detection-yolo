import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml
from ultralytics import YOLO


def resolve_training_device(preferred_device: Optional[str] = None) -> str:
    if preferred_device and preferred_device.lower() != "auto":
        return preferred_device

    if torch.cuda.is_available():
        return "0"

    raise RuntimeError(
        "CUDA is not available in this Python environment. Install a CUDA-enabled PyTorch build to train on the RTX 4060."
    )


def resolve_dataloader_workers(preferred_workers: Optional[int] = None) -> int:
    if preferred_workers is not None:
        return preferred_workers

    return 0 if os.name == "nt" else 8


def generate_data_yaml(
    dataset_root: str,
    output_yaml: str = "data.yaml",
    class_names: Optional[List[str]] = None,
) -> Path:
    if class_names is None:
        class_names = ["fire"]

    root = Path(dataset_root).resolve()
    yaml_path = Path(output_yaml)

    data = {
        "train": str((root / "images" / "train").resolve()),
        "val": str((root / "images" / "val").resolve()),
        "nc": len(class_names),
        "names": class_names,
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)

    return yaml_path


def train_yolov8(
    data_yaml: str,
    model_name: str = "yolov8n.pt",
    epochs: int = 50,
    batch: int = 16,
    imgsz: int = 640,
    project: str = "runs/detect",
    name: str = "fire_yolov8",
    device: Optional[str] = None,
    workers: Optional[int] = None,
):
    model = YOLO(model_name)
    device = resolve_training_device(device)
    workers = resolve_dataloader_workers(workers)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        project=project,
        name=name,
        device=device,
        workers=workers,
        amp=False,
        plots=True,
        val=True,
    )
    return results


def evaluate_yolov8(
    weights_path: str,
    data_yaml: str,
    split: str = "val",
    save_json_path: str = "evaluation_results/yolo_metrics.json",
) -> Dict[str, float]:
    model = YOLO(weights_path)
    metrics = model.val(data=data_yaml, split=split)

    output = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }

    out_path = Path(save_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("YOLO Evaluation Metrics")
    print(f"Precision: {output['precision']:.4f}")
    print(f"Recall: {output['recall']:.4f}")
    print(f"mAP50: {output['mAP50']:.4f}")
    print(f"mAP50-95: {output['mAP50_95']:.4f}")

    return output
