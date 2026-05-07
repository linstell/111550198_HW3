import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import tifffile as tiff
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from dataset import load_tif_image


CLASS_NAMES = ["class1", "class2", "class3", "class4"]


def mask_to_polygons(binary_mask, min_area=8):
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    polygons = []
    h, w = binary_mask.shape

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        epsilon = 0.002 * cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, epsilon, True)

        if len(contour) < 3:
            continue

        points = contour.reshape(-1, 2).astype(np.float32)
        points[:, 0] = np.clip(points[:, 0] / w, 0, 1)
        points[:, 1] = np.clip(points[:, 1] / h, 0, 1)

        if len(points) >= 3:
            polygons.append(points)

    return polygons


def save_image(image, out_path):
    # YOLO reads png/jpg better than tif.
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), image_bgr)


def convert_split(data_root, out_root, names, split):
    image_out = out_root / "images" / split
    label_out = out_root / "labels" / split
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    for name in tqdm(names, desc=f"Convert {split}"):
        sample_dir = data_root / name

        image = load_tif_image(sample_dir / "image.tif")
        h, w = image.shape[:2]

        image_path = image_out / f"{name}.png"
        label_path = label_out / f"{name}.txt"

        save_image(image, image_path)

        lines = []

        for class_idx, class_name in enumerate(CLASS_NAMES):
            mask_path = sample_dir / f"{class_name}.tif"
            if not mask_path.exists():
                continue

            class_mask = tiff.imread(str(mask_path))
            instance_ids = np.unique(class_mask)
            instance_ids = instance_ids[instance_ids != 0]

            for instance_id in instance_ids:
                binary_mask = (class_mask == instance_id).astype(np.uint8)
                polygons = mask_to_polygons(binary_mask)

                for polygon in polygons:
                    coords = polygon.reshape(-1)
                    coord_text = " ".join(f"{x:.6f}" for x in coords)
                    lines.append(f"{class_idx} {coord_text}")

        with open(label_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def main():
    data_root = Path("hw3-data-release/train")
    out_root = Path("yolo_dataset")

    if out_root.exists():
        shutil.rmtree(out_root)

    image_names = sorted([p.name for p in data_root.iterdir() if p.is_dir()])

    train_names = image_names
    val_names = image_names[:42]

    convert_split(data_root, out_root, train_names, "train")
    convert_split(data_root, out_root, val_names, "val")

    data_yaml = out_root / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {out_root.resolve().as_posix()}",
            "train: images/train",
            "val: images/val",
            "names:",
            "  0: class1",
            "  1: class2",
            "  2: class3",
            "  3: class4",
        ]),
        encoding="utf-8",
    )

    print("Saved YOLO dataset:", out_root)
    print("YAML:", data_yaml)


if __name__ == "__main__":
    main()