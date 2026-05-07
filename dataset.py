from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import tifffile as tiff
import torch
from torch.utils.data import Dataset


CLASS_NAMES = ["class1", "class2", "class3", "class4"]
CLASS_TO_ID = {
    "class1": 1,
    "class2": 2,
    "class3": 3,
    "class4": 4,
}


def load_tif_image(path: Path) -> np.ndarray:
    image = tiff.imread(str(path))

    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)

    if image.shape[-1] > 3:
        image = image[:, :, :3]

    if image.dtype != np.uint8:
        image = image.astype(np.float32)
        image = image - image.min()
        if image.max() > 0:
            image = image / image.max()
        image = (image * 255).astype(np.uint8)

    return image


def resize_image(image: np.ndarray, max_size: int = 1024):
    height, width = image.shape[:2]
    scale = min(max_size / max(height, width), 1.0)

    if scale == 1.0:
        return image, scale

    new_width = int(width * scale)
    new_height = int(height * scale)

    image = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR,
    )

    return image, scale


def resize_mask(mask: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return mask

    height, width = mask.shape[:2]
    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        mask,
        (new_width, new_height),
        interpolation=cv2.INTER_NEAREST,
    )


def extract_instances(class_mask: np.ndarray) -> List[np.ndarray]:
    instance_ids = np.unique(class_mask)
    instance_ids = instance_ids[instance_ids != 0]

    instances = []

    for instance_id in instance_ids:
        binary_mask = (class_mask == instance_id).astype(np.uint8)

        if binary_mask.sum() > 5:
            instances.append(binary_mask)

    return instances


def masks_to_boxes(masks: np.ndarray) -> np.ndarray:
    boxes = []

    for mask in masks:
        ys, xs = np.where(mask > 0)

        if len(xs) == 0 or len(ys) == 0:
            continue

        x_min = xs.min()
        y_min = ys.min()
        x_max = xs.max()
        y_max = ys.max()

        if x_max > x_min and y_max > y_min:
            boxes.append([x_min, y_min, x_max, y_max])

    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    return np.array(boxes, dtype=np.float32)


class CellInstanceDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        image_names: List[str],
        train: bool = True,
        max_size: int = 768,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.image_names = image_names
        self.train = train
        self.max_size = max_size
        self.max_instances = 500 if train else 700

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int):
        sample_name = self.image_names[idx]
        sample_dir = self.root_dir / sample_name

        image = load_tif_image(sample_dir / "image.tif")
        image, scale = resize_image(image, max_size=self.max_size)

        masks_list = []
        labels_list = []

        for class_name in CLASS_NAMES:
            mask_path = sample_dir / f"{class_name}.tif"

            if not mask_path.exists():
                continue

            class_mask = tiff.imread(str(mask_path))
            class_mask = resize_mask(class_mask, scale)

            instances = extract_instances(class_mask)

            for instance_mask in instances:
                masks_list.append(instance_mask)
                labels_list.append(CLASS_TO_ID[class_name])

        if len(masks_list) > self.max_instances:
            selected_indices = np.random.choice(
                len(masks_list),
                size=self.max_instances,
                replace=False,
            )
            masks_list = [masks_list[i] for i in selected_indices]
            labels_list = [labels_list[i] for i in selected_indices]

        if len(masks_list) == 0:
            masks = np.zeros(
                (0, image.shape[0], image.shape[1]),
                dtype=np.uint8,
            )
            labels = np.zeros((0,), dtype=np.int64)
        else:
            masks = np.stack(masks_list, axis=0).astype(np.uint8)
            labels = np.array(labels_list, dtype=np.int64)

        if self.train:
            image, masks = self.apply_augmentations(image, masks)
        
        boxes = masks_to_boxes(masks)   
    
        valid = []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box
            if x2 > x1 and y2 > y1:
                valid.append(i)

        if len(valid) > 0:
            masks = masks[valid]
            labels = labels[valid]
            boxes = boxes[valid]
        else:
            masks = np.zeros(
                (0, image.shape[0], image.shape[1]),
                dtype=np.uint8,
            )
            labels = np.zeros((0,), dtype=np.int64)
            boxes = np.zeros((0, 4), dtype=np.float32)
        
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": torch.as_tensor(masks, dtype=torch.uint8),
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": torch.as_tensor(
                [mask.sum() for mask in masks],
                dtype=torch.float32,
            ),
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }

        return image_tensor, target

    def apply_augmentations(
        self,
        image: np.ndarray,
        masks: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Color augmentation is memory-safe and helps stain variation.
        if np.random.rand() < 0.6:
            alpha = np.random.uniform(0.8, 1.25)
            beta = np.random.uniform(-15, 15)
            image = np.clip(image.astype(np.float32) * alpha + beta, 0, 255)
            image = image.astype(np.uint8)

        # Blur/noise on image only, no mask duplication.
        if np.random.rand() < 0.2:
            image = cv2.GaussianBlur(image, (3, 3), 0)

        return image, masks

def collate_fn(batch):
    return tuple(zip(*batch))