import torch
from ultralytics import YOLO
from pathlib import Path


def resolve_training_device(preferred_device: str = "auto") -> str:
    if preferred_device and preferred_device.lower() != "auto":
        return preferred_device

    if torch.cuda.is_available():
        return "0"

    raise RuntimeError(
        "CUDA is not available in this Python environment. Install a CUDA-enabled PyTorch build to train on the RTX 4060."
    )

# Set up paths
dataset_root = Path("fire_smoke").resolve()
train_images = dataset_root / "train" / "images"
val_images = dataset_root / "val" / "images"

# Create data.yaml with correct paths
yaml_content = f"""train: {train_images}
val: {val_images}
nc: 1
names:
- fire
"""

yaml_path = Path("fire_smoke_yolo.yaml")
with open(yaml_path, "w") as f:
    f.write(yaml_content)

print(f"Created {yaml_path}")
print(f"Train path: {train_images}")
print(f"Val path: {val_images}")

# Train the model
model = YOLO("yolov8s.pt")
device = resolve_training_device()

results = model.train(
    data=str(yaml_path),
    epochs=100,
    batch=16,
    imgsz=640,
    project="runs/detect",
    name="fire_smoke_yolov8s_100ep",
    device=device,
    amp=False,
    plots=True,
    val=True,
)

print("Training completed!")
