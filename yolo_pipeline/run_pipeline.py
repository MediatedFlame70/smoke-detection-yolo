import argparse
from pathlib import Path

from yolo_pipeline.conversion import convert_annotations_to_yolo
from yolo_pipeline.dataset_ops import split_to_yolo_structure
from yolo_pipeline.infer import run_inference
from yolo_pipeline.train_eval import evaluate_yolov8, generate_data_yaml, train_yolov8


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end YOLOv8 fire detection pipeline")

    parser.add_argument("--image-dir", required=True, help="Directory containing source images")
    parser.add_argument("--annotation-dir", required=True, help="Directory containing source annotations")
    parser.add_argument("--annotation-format", default="voc", choices=["voc", "custom"], help="Source annotation format")
    parser.add_argument("--converted-label-dir", default="converted_labels", help="Where converted YOLO labels are written")
    parser.add_argument("--dataset-root", default="dataset", help="Output YOLO dataset root")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    parser.add_argument("--model", default="yolov8n.pt", choices=["yolov8n.pt", "yolov8s.pt"], help="Pretrained YOLO model")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--run-name", default="fire_yolov8", help="Run name under runs/detect")
    parser.add_argument("--device", default="auto", help="Training device: auto, 0, cuda:0, cpu")
    parser.add_argument("--workers", type=int, default=None, help="Dataloader workers (default: 0 on Windows, 8 on Linux/macOS)")

    parser.add_argument("--skip-train", action="store_true", help="Skip training and only prepare dataset")
    parser.add_argument("--weights", default=None, help="Weights path for evaluation/inference (uses trained best.pt if omitted)")
    parser.add_argument("--infer-source", default=None, help="Optional image/video path for post-training inference")

    args = parser.parse_args()

    print("Step 1/5: Converting annotations to YOLO labels...")
    conversion_summary = convert_annotations_to_yolo(
        image_dir=args.image_dir,
        annotation_dir=args.annotation_dir,
        output_label_dir=args.converted_label_dir,
        input_format=args.annotation_format,
        class_map={"fire": 0, "smoke": 0},
    )
    print(conversion_summary)

    print("Step 2/5: Splitting dataset into train/val YOLO structure...")
    split_summary = split_to_yolo_structure(
        image_dir=args.image_dir,
        label_dir=args.converted_label_dir,
        dataset_root=args.dataset_root,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(split_summary)

    print("Step 3/5: Generating data.yaml...")
    data_yaml = generate_data_yaml(dataset_root=args.dataset_root, output_yaml="data.yaml", class_names=["fire"])
    print(f"Generated: {data_yaml}")

    trained_weights = None
    if not args.skip_train:
        print("Step 4/5: Training YOLOv8...")
        train_yolov8(
            data_yaml=str(data_yaml),
            model_name=args.model,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            name=args.run_name,
            device=args.device,
            workers=args.workers,
        )
        trained_weights = Path("runs") / "detect" / args.run_name / "weights" / "best.pt"

    weights_path = args.weights
    if weights_path is None:
        if trained_weights is not None:
            weights_path = str(trained_weights)
        else:
            raise ValueError("No weights provided. Pass --weights when --skip-train is used.")

    print("Step 5/5: Evaluating model...")
    evaluate_yolov8(weights_path=weights_path, data_yaml=str(data_yaml))

    if args.infer_source:
        print("Running optional inference...")
        run_inference(weights_path=weights_path, source=args.infer_source, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
