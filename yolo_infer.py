import argparse

from yolo_pipeline.infer import run_inference


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLOv8 inference on image/video/folder")
    parser.add_argument("--weights", required=True, help="Path to trained YOLO weights")
    parser.add_argument("--source", required=True, help="Image, video, webcam index, or folder path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--show", action="store_true", help="Display prediction window")
    args = parser.parse_args()

    run_inference(
        weights_path=args.weights,
        source=args.source,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        show=args.show,
    )


if __name__ == "__main__":
    main()
