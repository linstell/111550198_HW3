import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils
from tqdm import tqdm
from ultralytics import YOLO

from dataset import load_tif_image


def encode_binary_mask(binary_mask):
    binary_mask = np.asfortranarray(binary_mask.astype(np.uint8))
    encoded = mask_utils.encode(binary_mask)
    encoded["counts"] = encoded["counts"].decode("utf-8")
    return encoded


def box_xyxy_to_xywh(box):
    x1, y1, x2, y2 = box
    return [
        float(x1),
        float(y1),
        float(max(0.0, x2 - x1)),
        float(max(0.0, y2 - y1)),
    ]


def main():
    test_dir = Path("hw3-data-release/test_release")
    mapping_path = Path("hw3-data-release/test_image_name_to_ids.json")
    output_json = Path("outputs/test-results.json")

    model_path = Path(
        "runs/segment/runs_yolo/cell_yolo11m_768_final_seed11/weights/best.pt"
    )

    conf = 0.010
    imgsz = 768
    mask_threshold = 0.50
    top_k_per_image = 750

    model = YOLO(str(model_path))

    with open(mapping_path, "r", encoding="utf-8") as f:
        test_infos = json.load(f)

    results = []

    for info in tqdm(test_infos, desc="YOLO seed2 inference"):
        file_name = info["file_name"]
        image_id = int(info["id"])

        image = load_tif_image(test_dir / file_name)
        h, w = image.shape[:2]
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        pred = model.predict(
            source=image_bgr,
            imgsz=imgsz,
            conf=conf,
            iou=0.6,
            max_det=1000,
            verbose=False,
            retina_masks=False,
            device=0,
        )[0]

        if pred.masks is None:
            continue

        boxes = pred.boxes.xyxy.cpu().numpy()
        scores = pred.boxes.conf.cpu().numpy()
        classes = pred.boxes.cls.cpu().numpy().astype(int)

        image_results = []

        for i, (box, score, cls) in enumerate(zip(boxes, scores, classes)):
            mask = pred.masks.data[i].cpu().numpy()

            if mask.shape != (h, w):
                mask = cv2.resize(
                    mask.astype(np.float32),
                    (w, h),
                    interpolation=cv2.INTER_LINEAR,
                )

            binary_mask = (mask >= mask_threshold).astype(np.uint8)

            if binary_mask.sum() < 8:
                continue

            x1, y1, x2, y2 = box
            x1 = float(np.clip(x1, 0, w - 1))
            x2 = float(np.clip(x2, 0, w - 1))
            y1 = float(np.clip(y1, 0, h - 1))
            y2 = float(np.clip(y2, 0, h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            image_results.append({
                "image_id": image_id,
                "bbox": box_xyxy_to_xywh([x1, y1, x2, y2]),
                "score": float(score),
                "category_id": int(cls) + 1,
                "segmentation": encode_binary_mask(binary_mask),
            })

        image_results = sorted(
            image_results,
            key=lambda x: x["score"],
            reverse=True,
        )

        results.extend(image_results[:top_k_per_image])

    output_json.parent.mkdir(parents=True, exist_ok=True)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f)

    print("Saved:", output_json)
    print("Number of predictions:", len(results))


if __name__ == "__main__":
    main()