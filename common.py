"""Общие настройки, загрузка пар и готовой модели TorchGeo."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from vendor.fcsiam import FCSiamDiff


def settings(parser=None):
    parser = parser or argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/cpu.json"))
    parser.add_argument("--run", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.run = args.run or Path("runs") / args.config.stem
    args.run.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    return args, cfg


def model(pretrained=False):
    net = FCSiamDiff(encoder_name="mobilenet_v2", encoder_depth=3,
                     decoder_channels=(32, 16, 8), classes=1,
                     encoder_weights="imagenet" if pretrained else None)
    return net.to(memory_format=torch.channels_last)


def restore(args, cfg):
    saved = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    if saved["size"] != [cfg["height"], cfg["width"]]:
        raise ValueError("Разрешение конфигурации не совпадает с весами")
    net = model()
    net.load_state_dict(saved["model"])
    return net.to(args.device).eval(), saved["threshold"]


normalize = v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def tensors(array):
    # HWC -> две даты с тремя каналами и одна бинарная маска.
    rgb = array[:6].reshape(2, 3, *array.shape[1:]).float() / 255
    return normalize(rgb), array[6:].float()


class Pairs(Dataset):
    def __init__(self, cfg, split):
        root = Path("data") / f"{cfg['height']}x{cfg['width']}"
        with (root / f"{split}.csv").open() as stream:
            self.files = [root / split / row["file"] for row in csv.DictReader(stream)]
        self.transform = None
        if split == "train" and cfg["augment"]:
            self.transform = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip()])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        array = torch.from_numpy(np.load(self.files[index])).permute(2, 0, 1)
        if self.transform:
            array = self.transform(array)
        return tensors(array)


def loader(cfg, split):
    return DataLoader(Pairs(cfg, split), batch_size=cfg["batch_size"], shuffle=split == "train")


def prepare_batch(batch, device, non_blocking=False):
    x, y = batch
    x = x.permute(0, 1, 3, 4, 2).contiguous().permute(0, 1, 4, 2, 3)
    return x.to(device), y.to(device)
