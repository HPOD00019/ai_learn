"""Разрезает исходные ZIP LEVIR-CD без промежуточной распаковки."""
import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile
from urllib.request import urlretrieve

import cv2
import numpy as np

URL = "https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/resolve/main/"
COUNTS = {"val": 64, "test": 128, "train": 445}


def cut(split, archive, out, h, w):
    dest = out / split
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    with ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.startswith("A/") and n.endswith(".png"))
        if len(names) != COUNTS[split]:
            raise ValueError(f"{split}: ожидалось {COUNTS[split]} пар, найдено {len(names)}")
        for name in names:
            arrays = []
            for folder in ("A", "B", "label"):
                raw = z.read(folder + name[1:])
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None or img.shape[:2] != (1024, 1024):
                    raise ValueError(name)
                arrays.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            # Одинаковые координаты для обеих дат и разметки.
            for y in range(0, 1024, 256):
                for x in (0, 512):
                    a, b, mask = [cv2.resize(im[y:y+256, x:x+512], (w, h),
                                             interpolation=cv2.INTER_AREA) for im in arrays]
                    binary = (mask[:, :, :1] >= 128).astype(np.uint8)
                    file = f"{Path(name).stem}_{y}_{x}.npy"
                    np.save(dest / file, np.dstack((a, b, binary)))
                    records.append((file, Path(name).name, x, y, int(binary.sum())))
    with (out / f"{split}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "scene", "x", "y", "changed_pixels"])
        writer.writerows(records)
    print(split, len(records), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cpu.json")
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    h, w = cfg["height"], cfg["width"]
    out = Path(f"data/{h}x{w}")
    args.raw.mkdir(exist_ok=True, parents=True)
    for split in COUNTS:
        archive = args.raw / f"{split}.zip"
        if args.download and not archive.exists():
            temp = archive.with_suffix(".part")
            urlretrieve(URL + archive.name, temp)
            temp.replace(archive)
        cut(split, archive, out, h, w)
