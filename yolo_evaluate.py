import argparse

from yolo_pipeline.train_eval import evaluate_yolov8


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 weights")
    parser.add_argument("--weights", required=True, help="Path to trained weights (best.pt)")
    parser.add_argument("--data-yaml", default="data.yaml", help="Path to data.yaml")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split to evaluate")
    args = parser.parse_args()

    evaluate_yolov8(weights_path=args.weights, data_yaml=args.data_yaml, split=args.split)


if __name__ == "__main__":
    main()
