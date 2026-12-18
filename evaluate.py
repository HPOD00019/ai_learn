"""Оценка на всех пикселях тестовой части, включая пустые маски."""
import csv
import cv2
import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support, jaccard_score, accuracy_score
from common import settings, restore, loader, prepare_batch


def example(folder, file, prediction):
    sample = np.load(file)
    a, b = sample[:, :, :3], sample[:, :, 3:6]
    truth = sample[:, :, 6] * 255
    pred = prediction * 255
    for name, image in (("A", a), ("B", b)):
        cv2.imwrite(str(folder / f"{file.stem}_{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    panels = [a, b, cv2.cvtColor(truth, cv2.COLOR_GRAY2RGB), cv2.cvtColor(pred, cv2.COLOR_GRAY2RGB)]
    strip = cv2.resize(np.hstack(panels), (1024, 128), interpolation=cv2.INTER_NEAREST)
    strip = cv2.copyMakeBorder(strip, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
    for i, title in enumerate(["Before", "After", "Ground truth", "Prediction"]):
        cv2.putText(strip, title, (i*256+8, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,)*3, 1, cv2.LINE_AA)
    cv2.imwrite(str(folder / f"{file.stem}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))


def metrics(counts):
    # Веса четырёх комбинаций (истина, прогноз) экономят память на больших снимках.
    y, p = [0, 0, 1, 1], [0, 1, 0, 1]
    kwargs = dict(average="binary", sample_weight=counts, zero_division=0)
    precision, recall, f1, _ = precision_recall_fscore_support(y, p, **kwargs)
    return dict(precision=precision, recall=recall, F1=f1, IoU=jaccard_score(y, p, **kwargs),
                accuracy=accuracy_score(y, p, sample_weight=counts))


@torch.inference_mode()
def main():
    args, cfg = settings()
    net, threshold = restore(args, cfg)
    test = loader(cfg, "test")
    folder = args.run / "examples"
    folder.mkdir(exist_ok=True)
    counts = np.zeros(4, dtype=np.int64)
    index = 0
    selected = set()
    for batch in test:
        x, y = prepare_batch(batch, args.device)
        pred = (net(x).sigmoid() >= threshold).byte().cpu().numpy()
        truth = y.byte().cpu().numpy()
        counts += np.bincount((2 * truth + pred).ravel(), minlength=4)
        for mask, result in zip(truth[:, 0], pred[:, 0]):
            file = test.dataset.files[index]
            scene = file.stem.rsplit("_", 2)[0]
            if len(selected) < 5 and scene not in selected and mask.mean() > 0.04:
                example(folder, file, result)
                selected.add(scene)
            index += 1
    row = dict(split="test", pairs=index, threshold=threshold, **metrics(counts),
               **dict(zip(["TN", "FP", "FN", "TP"], counts)))
    with (args.run / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
