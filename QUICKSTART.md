# Quick Start Guide (YOLOv8 Only)

## 1. Install Dependencies

```bash
pip install -r requirements.txt
```

## 2. Convert Source Annotations to YOLO Labels

```bash
python yolo_convert_labels.py --image-dir "Datacluster Fire and Smoke Sample/Datacluster Fire and Smoke Sample" --annotation-dir "Annotations/Annotations" --output-label-dir converted_labels --format voc
```

## 3. Prepare Dataset Split (80/20)

```bash
python yolo_prepare_dataset.py --image-dir "Datacluster Fire and Smoke Sample/Datacluster Fire and Smoke Sample" --label-dir converted_labels --dataset-root dataset --val-ratio 0.2 --seed 42
```

Resulting structure:

```
dataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

## 4. Train YOLOv8

```bash
python yolo_train.py --dataset-root dataset --model yolov8n.pt --epochs 50 --batch 16 --imgsz 640 --run-name fire_yolov8
```

Switch to a larger model if needed:

```bash
python yolo_train.py --dataset-root dataset --model yolov8s.pt --epochs 50 --batch 16 --imgsz 640 --run-name fire_yolov8s
```

## 5. Evaluate

```bash
python yolo_evaluate.py --weights runs/detect/fire_yolov8/weights/best.pt --data-yaml data.yaml
```

Metrics printed:
- precision
- recall
- mAP50
- mAP50-95

## 6. Inference

Single image:

```bash
python yolo_infer.py --weights runs/detect/fire_yolov8/weights/best.pt --source test.jpg --show
```

Folder or video:

```bash
python yolo_infer.py --weights runs/detect/fire_yolov8/weights/best.pt --source test_images --conf 0.25
```

## 7. Optional Streamlit UI

```bash
streamlit run yolo_pipeline/streamlit_app.py
```
