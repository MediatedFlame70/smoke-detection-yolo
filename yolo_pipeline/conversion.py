import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def xyxy_to_yolo(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    image_width: float,
    image_height: float,
) -> Tuple[float, float, float, float]:
    """Convert absolute XYXY bbox to normalized YOLO XYWH format."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Image dimensions must be positive.")

    box_width = max(0.0, x_max - x_min)
    box_height = max(0.0, y_max - y_min)
    x_center = x_min + box_width / 2.0
    y_center = y_min + box_height / 2.0

    x_center_n = clamp01(x_center / image_width)
    y_center_n = clamp01(y_center / image_height)
    width_n = clamp01(box_width / image_width)
    height_n = clamp01(box_height / image_height)

    return x_center_n, y_center_n, width_n, height_n


def _format_yolo_line(class_id: int, box: Tuple[float, float, float, float]) -> str:
    return f"{class_id} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}"


def parse_voc_xml_to_yolo_lines(
    xml_path: Path,
    class_map: Dict[str, int],
) -> List[str]:
    """Convert a Pascal VOC XML file into YOLO label lines."""
    root = ET.parse(xml_path).getroot()

    size_node = root.find("size")
    if size_node is None:
        return []

    width = float(size_node.findtext("width", default="0"))
    height = float(size_node.findtext("height", default="0"))
    if width <= 0 or height <= 0:
        return []

    lines: List[str] = []
    for obj in root.findall("object"):
        name = obj.findtext("name", default="").strip().lower()
        if name not in class_map:
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        try:
            x_min = float(bndbox.findtext("xmin", default="0"))
            y_min = float(bndbox.findtext("ymin", default="0"))
            x_max = float(bndbox.findtext("xmax", default="0"))
            y_max = float(bndbox.findtext("ymax", default="0"))
        except ValueError:
            continue

        yolo_box = xyxy_to_yolo(x_min, y_min, x_max, y_max, width, height)
        lines.append(_format_yolo_line(class_map[name], yolo_box))

    return lines


def parse_custom_label_to_yolo_lines(
    label_path: Path,
    image_width: float,
    image_height: float,
    default_class_id: int = 0,
) -> List[str]:
    """
    Convert generic custom label text into YOLO lines.

    Supported rows:
    - x_min y_min x_max y_max
    - class_id x_min y_min x_max y_max
    """
    lines: List[str] = []

    with open(label_path, "r", encoding="utf-8") as file_handle:
        for raw in file_handle:
            text = raw.strip()
            if not text:
                continue

            parts = text.split()
            if len(parts) not in {4, 5}:
                continue

            try:
                if len(parts) == 4:
                    class_id = default_class_id
                    x_min, y_min, x_max, y_max = map(float, parts)
                else:
                    class_id = int(float(parts[0]))
                    x_min, y_min, x_max, y_max = map(float, parts[1:])
            except ValueError:
                continue

            yolo_box = xyxy_to_yolo(x_min, y_min, x_max, y_max, image_width, image_height)
            lines.append(_format_yolo_line(class_id, yolo_box))

    return lines


def _find_matching_image(image_dir: Path, stem: str) -> Optional[Path]:
    for ext in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def convert_annotations_to_yolo(
    image_dir: str,
    annotation_dir: str,
    output_label_dir: str,
    input_format: str = "voc",
    class_map: Optional[Dict[str, int]] = None,
) -> Dict[str, int]:
    """
    Convert annotation files to YOLO .txt labels.

    input_format:
    - voc: Pascal VOC XML files
    - custom: plain text labels in XYXY style
    """
    image_dir_path = Path(image_dir)
    annotation_dir_path = Path(annotation_dir)
    output_label_dir_path = Path(output_label_dir)
    output_label_dir_path.mkdir(parents=True, exist_ok=True)

    if class_map is None:
        class_map = {"fire": 0}

    converted = 0
    empty_labels = 0
    skipped = 0

    if input_format == "voc":
        annotation_files = sorted(annotation_dir_path.glob("*.xml"))
    elif input_format == "custom":
        annotation_files = sorted(annotation_dir_path.glob("*.txt"))
    else:
        raise ValueError(f"Unsupported input_format: {input_format}")

    for ann_path in annotation_files:
        stem = ann_path.stem
        image_path = _find_matching_image(image_dir_path, stem)
        if image_path is None:
            skipped += 1
            continue

        if input_format == "voc":
            yolo_lines = parse_voc_xml_to_yolo_lines(ann_path, class_map=class_map)
        else:
            from PIL import Image

            with Image.open(image_path) as image:
                w, h = image.size
            yolo_lines = parse_custom_label_to_yolo_lines(ann_path, image_width=w, image_height=h)

        output_txt = output_label_dir_path / f"{stem}.txt"
        with open(output_txt, "w", encoding="utf-8") as out_f:
            if yolo_lines:
                out_f.write("\n".join(yolo_lines) + "\n")
                converted += 1
            else:
                empty_labels += 1

    summary = {
        "converted": converted,
        "empty_labels": empty_labels,
        "skipped_missing_images": skipped,
        "total_annotations": len(annotation_files),
    }

    summary_file = output_label_dir_path / "conversion_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
