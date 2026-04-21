import argparse

from yolo_pipeline.conversion import convert_annotations_to_yolo


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert annotations to YOLO label format")
    parser.add_argument("--image-dir", required=True, help="Directory containing images")
    parser.add_argument("--annotation-dir", required=True, help="Directory containing source annotations")
    parser.add_argument("--output-label-dir", default="converted_labels", help="Output directory for YOLO .txt labels")
    parser.add_argument("--format", default="voc", choices=["voc", "custom"], help="Annotation format")
    args = parser.parse_args()

    summary = convert_annotations_to_yolo(
        image_dir=args.image_dir,
        annotation_dir=args.annotation_dir,
        output_label_dir=args.output_label_dir,
        input_format=args.format,
        class_map={"fire": 0, "smoke": 0},
    )
    print("Conversion summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
