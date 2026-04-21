import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]


def create_dataset_structure(dataset_root: str) -> Dict[str, Path]:
    root = Path(dataset_root)
    paths = {
        "images_train": root / "images" / "train",
        "images_val": root / "images" / "val",
        "labels_train": root / "labels" / "train",
        "labels_val": root / "labels" / "val",
    }

    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    return paths


def _collect_images(image_dir: Path) -> List[Path]:
    files: List[Path] = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(image_dir.glob(f"*{ext}"))
        files.extend(image_dir.glob(f"*{ext.upper()}"))
    return sorted(set(files))


def _copy_or_link(src: Path, dst: Path, use_symlink: bool) -> None:
    if dst.exists():
        dst.unlink()
    if use_symlink:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def split_to_yolo_structure(
    image_dir: str,
    label_dir: str,
    dataset_root: str = "dataset",
    val_ratio: float = 0.2,
    seed: int = 42,
    use_symlink: bool = False,
) -> Dict[str, int]:
    """Split image-label pairs into YOLO train/val directory structure."""
    image_dir_path = Path(image_dir)
    label_dir_path = Path(label_dir)

    paths = create_dataset_structure(dataset_root)

    all_images = _collect_images(image_dir_path)
    pairs: List[Tuple[Path, Path]] = []

    for image_path in all_images:
        label_path = label_dir_path / f"{image_path.stem}.txt"
        if label_path.exists():
            pairs.append((image_path, label_path))

    if not pairs:
        raise ValueError("No image/label pairs found for splitting.")

    random.seed(seed)
    random.shuffle(pairs)

    val_count = max(1, int(len(pairs) * val_ratio))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    for image_path, label_path in train_pairs:
        _copy_or_link(image_path, paths["images_train"] / image_path.name, use_symlink)
        _copy_or_link(label_path, paths["labels_train"] / label_path.name, use_symlink)

    for image_path, label_path in val_pairs:
        _copy_or_link(image_path, paths["images_val"] / image_path.name, use_symlink)
        _copy_or_link(label_path, paths["labels_val"] / label_path.name, use_symlink)

    summary = {
        "total_pairs": len(pairs),
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "val_ratio": val_ratio,
        "seed": seed,
        "dataset_root": str(Path(dataset_root).resolve()),
    }

    with open(Path(dataset_root) / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
