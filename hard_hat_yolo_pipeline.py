# Hard Hat Detection with YOLO: dataset conversion, split, training, evaluation.
# Run in Kaggle or Colab after `pip install ultralytics kagglehub`.
# Each section can be pasted into its own notebook cell.

import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# 0. Config
# ---------------------------------------------------------------------------
# "helmet" = worker wearing a hard hat -> class 0
# "head"   = bare head, i.e. no helmet  -> class 1
# "person" is dropped to keep the project to helmet vs no_helmet.
CLASS_MAP = {"helmet": 0, "head": 1}
CLASS_NAMES = ["helmet", "no_helmet"]

SEED = 42
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
OUT_DIR = Path("/kaggle/working/hard_hat")


# ---------------------------------------------------------------------------
# 1. Dataset preparation
# ---------------------------------------------------------------------------
def voc_to_yolo(xml_path, class_map=CLASS_MAP):
    """Convert one Pascal VOC XML file into YOLO label lines.

    Returns (image_filename, [label lines]). Boxes are clipped to the image
    and degenerate boxes are skipped.
    """
    root = ET.parse(xml_path).getroot()
    filename = root.find("filename").text
    img_w = int(root.find("size/width").text)
    img_h = int(root.find("size/height").text)

    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in class_map:
            continue

        bb = obj.find("bndbox")
        xmin = max(0.0, float(bb.find("xmin").text))
        ymin = max(0.0, float(bb.find("ymin").text))
        xmax = min(float(img_w), float(bb.find("xmax").text))
        ymax = min(float(img_h), float(bb.find("ymax").text))
        if xmax <= xmin or ymax <= ymin:
            continue

        xc = (xmin + xmax) / 2 / img_w
        yc = (ymin + ymax) / 2 / img_h
        bw = (xmax - xmin) / img_w
        bh = (ymax - ymin) / img_h
        lines.append(f"{class_map[name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return filename, lines


def build_yolo_dataset(images_dir, annotations_dir, out_dir=OUT_DIR, seed=SEED):
    """Split images into train/val/test and write images + YOLO labels."""
    images_dir, annotations_dir, out_dir = Path(images_dir), Path(annotations_dir), Path(out_dir)

    # Only keep images that have an annotation file.
    stems = sorted(p.stem for p in annotations_dir.glob("*.xml"))
    random.Random(seed).shuffle(stems)

    n = len(stems)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])
    split_stems = {
        "train": stems[:n_train],
        "val": stems[n_train:n_train + n_val],
        "test": stems[n_train + n_val:],
    }

    counts = {}
    for split, split_list in split_stems.items():
        img_out = out_dir / "images" / split
        lbl_out = out_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        n_objs = 0
        for stem in split_list:
            filename, lines = voc_to_yolo(annotations_dir / f"{stem}.xml")
            src_img = images_dir / filename
            if not src_img.exists():
                continue

            shutil.copy(src_img, img_out / filename)
            (lbl_out / f"{stem}.txt").write_text("\n".join(lines))
            n_objs += len(lines)

        counts[split] = (len(split_list), n_objs)

    for split, (n_imgs, n_objs) in counts.items():
        print(f"{split:5s}: {n_imgs} images, {n_objs} boxes")
    return out_dir


def write_data_yaml(out_dir=OUT_DIR):
    """Write data.yaml pointing YOLO at the split folders."""
    out_dir = Path(out_dir)
    yaml_text = (
        f"path: {out_dir}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml_text)
    print(yaml_text)
    return yaml_path


# ---------------------------------------------------------------------------
# 2. Training
# ---------------------------------------------------------------------------
def train(data_yaml, epochs=30, imgsz=640):
    model = YOLO("yolov8s.pt")  # pretrained; yolov5s.pt also works with the same CLI
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        seed=SEED,
        project="/kaggle/working/runs",
        name="hard_hat",
        exist_ok=True,
    )
    best = Path(results.save_dir) / "weights" / "best.pt"
    print("Best weights:", best)
    return best


# ---------------------------------------------------------------------------
# 3. Evaluation
# ---------------------------------------------------------------------------
def evaluate(best_weights, data_yaml):
    model = YOLO(str(best_weights))
    metrics = model.val(data=str(data_yaml), split="test", imgsz=640)

    print(f"mAP@0.5:      {metrics.box.map50:.3f}")
    print(f"mAP@0.5:0.95: {metrics.box.map:.3f}")
    print(f"Precision:    {metrics.box.mp:.3f}")
    print(f"Recall:       {metrics.box.mr:.3f}")
    return model


def show_predictions(model, test_images_dir, n=6, conf=0.25):
    """Run the model on test images and display boxes with labels."""
    paths = sorted(Path(test_images_dir).glob("*.png"))[:n]
    results = model.predict(source=[str(p) for p in paths], conf=conf, imgsz=640, verbose=False)

    cols = 3
    rows = (len(results) + cols - 1) // cols
    plt.figure(figsize=(5 * cols, 5 * rows))
    for i, r in enumerate(results):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB))
        plt.title(Path(r.path).name)
        plt.axis("off")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import kagglehub

    dataset_path = Path(kagglehub.dataset_download("andrewmvd/hard-hat-detection"))
    out = build_yolo_dataset(dataset_path / "images", dataset_path / "annotations")
    data_yaml = write_data_yaml(out)

    best = train(data_yaml, epochs=30, imgsz=640)
    model = evaluate(best, data_yaml)
    show_predictions(model, out / "images" / "test")
