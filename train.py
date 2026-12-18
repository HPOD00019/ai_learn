"""Обучение с помощью готового тренера PyTorch Ignite."""
import csv
import torch
from ignite.engine import create_supervised_trainer, create_supervised_evaluator, Events
from ignite.metrics import Fbeta
from common import settings, model, loader, prepare_batch


def main():
    args, cfg = settings()
    train, val = loader(cfg, "train"), loader(cfg, "val")
    net = model(cfg["imagenet"]).to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["lr"])
    weight = torch.tensor([cfg["positive_weight"]], device=args.device)
    loss = torch.nn.BCEWithLogitsLoss(pos_weight=weight)
    trainer = create_supervised_trainer(net, optimizer, loss, device=args.device,
                                        prepare_batch=prepare_batch)
    # Выбор порога и эпохи только по валидационной части.
    scores = {
        str(t): Fbeta(beta=1, output_transform=lambda pair, t=t:
                      ((pair[0].sigmoid() >= t).long(), pair[1].long()))
        for t in (0.3, 0.5, 0.7, 0.85)
    }
    evaluator = create_supervised_evaluator(net, metrics=scores, device=args.device,
                                             prepare_batch=prepare_batch)
    best = -1
    history = args.run / "history.csv"
    history.write_text("epoch,threshold,val_f1\n")

    @trainer.on(Events.ITERATION_COMPLETED(every=50))
    def progress(engine):
        print("Итерация", engine.state.iteration, "BCE", round(engine.state.output, 4))

    @trainer.on(Events.EPOCH_COMPLETED)
    def validate(engine):
        nonlocal best
        values = evaluator.run(val).metrics
        threshold = max(values, key=values.get)
        score = float(values[threshold])
        epoch = engine.state.epoch
        print(epoch, values)
        with history.open("a", newline="") as stream:
            csv.writer(stream).writerow([epoch, threshold, score])
        if score > best:
            best = score
            torch.save({"model": net.state_dict(), "threshold": float(threshold),
                        "epoch": epoch, "size": [cfg["height"], cfg["width"]]},
                       args.run / "best.pt")

    trainer.run(train, max_epochs=cfg["epochs"])


if __name__ == "__main__":
    main()
