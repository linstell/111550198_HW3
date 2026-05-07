# HW3 - Instance Segmentation for Cell Images

**Name:** Lina Tarnueva  
**Student ID:** 111550198  

---

## Introduction

This project is for Homework 3 of Visual Recognition using Deep Learning.  
The task is to perform **instance segmentation** on microscopy images and detect four types of cells.

The dataset is provided in `.tif` format, which requires custom preprocessing. In this project, we build a complete pipeline including:

- Data preprocessing and format conversion  
- Model training using YOLO segmentation  
- Inference and submission generation  

We use an **Ultralytics YOLO-based segmentation model** and focus on improving performance through **data processing and inference optimization**, rather than modifying the model architecture.

---

## Environment Setup

Python version: **3.10**

It is recommended to use a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
```
Install dependencies:

```bash
pip install ultralytics opencv-python numpy pandas matplotlib tqdm pycocotools tifffile
```

---
## Usage

### 1. Convert dataset to YOLO format

```bash
python src/convert_to_yolo_seg.py
```
This converts .tif images and masks into YOLO segmentation format.

### 2. Train the model

```bash
python src/train_final_experiment.py
```

Key training settings:

- Model: YOLO11m-seg
- Image size: 768
- Optimizer: AdamW
- Learning rate: 0.0002

### 3. Run inference
```bash
python src/infer_yolo_to_coco.py
```
This generates predictions in COCO JSON format: outputs/test-results.json

## Leaderboard Result
29 : 0.458
<img width="3047" height="393" alt="image" src="https://github.com/user-attachments/assets/b23c851f-efe1-43ef-82ce-64b89b0eab49" />

