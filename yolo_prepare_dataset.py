import argparse

from yolo_pipeline.dataset_ops import split_to_yolo_structure


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset train/val directory structure")
    parser.add_argument("--image-dir", required=True, help="Directory containing images")
    parser.add_argument("--label-dir", required=True, help="Directory containing YOLO labels")
    parser.add_argument("--dataset-root", default="dataset", help="Output dataset root")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--symlink", action="store_true", help="Use symlink instead of copy")
    args = parser.parse_args()

    summary = split_to_yolo_structure(
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        dataset_root=args.dataset_root,
        val_ratio=args.val_ratio,
        seed=args.seed,
        use_symlink=args.symlink,
    )

    print("Split summary:")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
