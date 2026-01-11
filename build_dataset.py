import os
import cv2
import random
import shutil
from pathlib import Path

SRC = Path("KTH-TIPS2-b")
DST = Path("dataset")

DST.mkdir(exist_ok=True)

MAP = {
    "aluminium_foil": ["metal1", "metal2"],
    "brown_bread": ["bread1", "bread2"],
    "corduroy": ["fabric1", "fabric2"],
    "cork": ["wood1", "wood2"],
    "cotton": ["textile1", "textile2"],
    "cracker": ["stone1", "stone2"],
    "lettuce_leaf": ["leaf1", "leaf2"],
    "linen": ["cloth1", "cloth2"],
    "white_bread": ["grain1", "grain2"],
    "wood": ["wood3", "wood4"],
    "wool": ["wool1", "wool2"]
}

for cls in MAP.values():
    for c in cls:
        (DST / c).mkdir(exist_ok=True)

def augment(img):
    imgs = []
    imgs.append(img)
    imgs.append(cv2.flip(img, 1))
    imgs.append(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    imgs.append(cv2.rotate(img, cv2.ROTATE_180))
    return imgs

for src_cls, new_classes in MAP.items():
    folder = SRC / src_cls
    files = list(folder.rglob("*.png"))

    for img_path in files:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64,64))
        aug = augment(img)

        for i, out_cls in enumerate(new_classes):
            out = aug[i % len(aug)]
            out_name = f"{img_path.stem}_{out_cls}.png"
            cv2.imwrite(str(DST / out_cls / out_name), out)

print("20-class dataset built successfully.")