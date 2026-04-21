from pathlib import Path
from typing import Any

from ultralytics import YOLO


def run_inference(
    weights_path: str,
    source: str,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    save: bool = True,
    show: bool = False,
    project: str = "runs/detect",
    name: str = "predict",
) -> Any:
    model = YOLO(weights_path)
    results = model.predict(
        source=source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        save=save,
        show=show,
        project=project,
        name=name,
    )

    print(f"Inference completed on source: {source}")
    if save:
        run_dir = Path(project) / name
        print(f"Saved visual results under: {run_dir}")

    return results
