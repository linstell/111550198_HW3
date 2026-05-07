from ultralytics import YOLO


def main():
    model = YOLO("yolo11m-seg.pt")

    model.train(
        data="yolo_dataset/data.yaml",
        task="segment",

        epochs=160,
        imgsz=768,
        batch=1,
        workers=0,
        device=0,

        optimizer="AdamW",
        lr0=0.0002,
        lrf=0.01,
        weight_decay=0.0007,
        cos_lr=True,
        patience=45,

        mask_ratio=4,
        overlap_mask=True,

        mosaic=0.8,
        close_mosaic=35,
        fliplr=0.5,
        flipud=0.0,
        scale=0.35,
        translate=0.08,

        seed=11,
        exist_ok=False,

        plots=False,
        project="runs_yolo",
        name="cell_yolo11m_768_final_seed11",
    )


if __name__ == "__main__":
    main()