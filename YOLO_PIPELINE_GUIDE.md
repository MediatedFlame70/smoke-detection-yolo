# YOLOv8 Fire Detection Pipeline

This guide uses a YOLOv8-only fire detection workflow.

## 1) Install dependencies

```powershell
pip install ultralytics PyYAML opencv-python streamlit
```

For RTX 4060 training, install a CUDA-enabled PyTorch wheel in the same environment before running the training step.

```powershell
pip install --upgrade --force-reinstall --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
```

Or add these packages to requirements and install normally.

## 2) Convert annotations to YOLO format

YOLO label format per line:

```text
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are normalized to [0, 1].

Run conversion:

```powershell
python yolo_convert_labels.py --image-dir "Datacluster Fire and Smoke Sample/Datacluster Fire and Smoke Sample" --annotation-dir "Annotations/Annotations" --output-label-dir converted_labels --format voc
```

The pipeline includes conversion function:

- `xyxy_to_yolo(x_min, y_min, x_max, y_max, image_width, image_height)`

## 3) Create YOLO folder structure and split data

Target structure:

```text
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

Split 80/20:

```powershell
python yolo_prepare_dataset.py --image-dir "Datacluster Fire and Smoke Sample/Datacluster Fire and Smoke Sample" --label-dir converted_labels --dataset-root dataset --val-ratio 0.2 --seed 42
```

## 4) Train YOLOv8

This automatically generates `data.yaml`:

```yaml
train: /absolute/path/dataset/images/train
val: /absolute/path/dataset/images/val
nc: 1
names: [fire]
```

Start training:

```powershell
python yolo_train.py --dataset-root dataset --model yolov8n.pt --epochs 50 --batch 16 --imgsz 640 --run-name fire_yolov8 --device auto
```

You can switch to `yolov8s.pt`.

## 5) Evaluate and print metrics

```powershell
python yolo_evaluate.py --weights runs/detect/fire_yolov8/weights/best.pt --data-yaml data.yaml
```

Printed metrics:
- precision
- recall
- mAP50
- mAP50-95

Saved to:
- `evaluation_results/yolo_metrics.json`
- YOLO plots/checkpoints under `runs/detect/fire_yolov8`

## 6) Inference on image/video/folder

```powershell
python yolo_infer.py --weights runs/detect/fire_yolov8/weights/best.pt --source test_images --conf 0.25
```

Or single image:

```powershell
python yolo_infer.py --weights runs/detect/fire_yolov8/weights/best.pt --source test.jpg --show
```

## 7) Optional: Streamlit UI

```powershell
streamlit run yolo_pipeline/streamlit_app.py
```

Features:
- Upload image/video
- Load YOLO weights
- Display detection output with boxes

## 8) One-command full pipeline

```powershell
python -m yolo_pipeline.run_pipeline --image-dir "Datacluster Fire and Smoke Sample/Datacluster Fire and Smoke Sample" --annotation-dir "Annotations/Annotations" --annotation-format voc --dataset-root dataset --epochs 50 --batch 16 --imgsz 640 --model yolov8n.pt --run-name fire_yolov8 --device auto --infer-source test_images
```
