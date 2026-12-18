"""Бинарная маска и красная подсветка изменений для совмещённых снимков."""
import argparse
from pathlib import Path
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import albumentations as A
import cv2
import numpy as np
import torch
from common import settings, restore, tensors


def read(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Не удалось прочитать {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("prediction"))
    args, cfg = settings(parser)
    a, b = read(args.before), read(args.after)
    if a.shape != b.shape:
        raise ValueError("Снимки должны иметь одинаковый размер")
    net, threshold = restore(args, cfg)
    height, width = a.shape[:2]
    h, w = cfg["height"], cfg["width"]
    # Поддерживаются готовый фрагмент модели и сцены в исходном масштабе.
    th, tw = (h, w) if (height, width) == (h, w) else (256, 512)
    transform = A.Compose([
        A.PadIfNeeded(min_height=th, min_width=tw, position="top_left",
                      border_mode=cv2.BORDER_REPLICATE),
        A.Resize(h, w, interpolation=cv2.INTER_AREA)
    ], additional_targets={"after": "image"})
    output = np.zeros((height, width), np.uint8)
    for y in range(0, height, th):
        for x in range(0, width, tw):
            first = a[y:y+th, x:x+tw]
            second = b[y:y+th, x:x+tw]
            dy, dx = first.shape[:2]
            tiles = transform(image=first, after=second)
            images = np.dstack((tiles["image"], tiles["after"]))
            pair, _ = tensors(torch.from_numpy(images).permute(2, 0, 1))
            prob = net(pair[None].to(args.device)).sigmoid()[0, 0].cpu().numpy()
            mask = (prob >= threshold).astype(np.uint8) * 255
            output[y:y+dy, x:x+dx] = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)[:dy, :dx]
    overlay = b.copy()
    overlay[output > 0] = 0.45 * b[output > 0] + np.array([140, 0, 0])
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, image in [("mask.png", output), ("overlay.png", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))]:
        if not cv2.imwrite(str(args.out / filename), image):
            raise OSError(filename)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
