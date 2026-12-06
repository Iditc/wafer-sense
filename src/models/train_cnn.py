"""Train the baseline CNN and evaluate it on val (test stays closed).

Run (Colab GPU): python -m src.models.train_cnn
Quick local check: python -m src.models.train_cnn --limit 2000 --epochs 2 --workers 0 --name _smoke
Few labels: --label-frac 0.01 (give more epochs: each epoch is short).
Never-seen type: --exclude Scratch (val F1 macro then counts Scratch as 0; compare with the embedding tests).
Active-learning label set: --al-strategy margin --al-budget 4840 trains on the first
4,840 wafers that strategy picked in the simulation (week 4, day 8b).
Fine-tune: --init simclr_t02 starts the conv blocks from that SimCLR checkpoint instead of random weights.
Metric learning: --loss arcface (with --margin, --scale) uses the cosine head and ArcFace loss (week 5).
"""
import argparse

import matplotlib.pyplot as plt
import torch
from torch import nn

from src.active.full_cnn import budget_rows
from src.config import CHECKPOINT_DIR, RANDOM_SEED
from src.data.plot_utils import save, setup_style
from src.models.arcface import MARGIN, SCALE, ArcFaceLoss
from src.models.cnn import WaferCNN, count_params
from src.models.dataset import class_weights
from src.models.metrics import evaluate, plot_confusion, save_metrics, summary_line
from src.models.train_utils import fit, get_device, make_loaders, predict, set_seed


def parse_args() -> argparse.Namespace:
    """Command-line settings; the defaults are the baseline run."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="cnn_baseline", help="name for metrics, figures and weights")
    p.add_argument("--size", type=int, default=64, help="input map size (cache must exist)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--no-schedule", action="store_true", help="constant lr, no cosine decay")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--no-weights", action="store_true", help="plain loss, no class weights")
    p.add_argument("--channels", type=int, default=2, choices=[1, 2],
                   help="2 = one-hot input, 1 = raw map scaled to 0..1")
    p.add_argument("--seed", type=int, default=RANDOM_SEED, help="change to measure run-to-run noise")
    p.add_argument("--label-frac", type=float, default=None,
                   help="train on this share of each class's labels (e.g. 0.01)")
    p.add_argument("--exclude", default=None, help="defect type left out of train and val (e.g. Scratch)")
    p.add_argument("--al-strategy", default=None, help="label set picked by this AL strategy")
    p.add_argument("--al-budget", type=int, default=None, help="number of labels of that set")
    p.add_argument("--init", default=None, help="SimCLR checkpoint name to start the conv blocks from")
    p.add_argument("--loss", default="ce", choices=["ce", "arcface"],
                   help="ce = plain cross-entropy (linear head); arcface = cosine head + angle margin")
    p.add_argument("--margin", type=float, default=MARGIN, help="ArcFace angle margin (radians)")
    p.add_argument("--scale", type=float, default=SCALE, help="ArcFace cosine scale")
    p.add_argument("--limit", type=int, default=None, help="use only N wafers per split (testing)")
    p.add_argument("--workers", type=int, default=2)
    return p.parse_args()


def load_encoder(model: WaferCNN, name: str) -> None:
    """Copy the conv blocks of a SimCLR checkpoint into the CNN; the class head stays random."""
    state = torch.load(CHECKPOINT_DIR / f"{name}.pt", map_location="cpu")
    blocks = {k.removeprefix("blocks."): v for k, v in state.items() if k.startswith("blocks.")}
    model.blocks.load_state_dict(blocks)  # strict: every layer must match
    print(f"Conv blocks loaded from {name}.pt ({len(blocks)} tensors)")


def plot_history(history: list[dict], name: str) -> None:
    """Learning rate, train loss and val F1 macro per epoch, side by side."""
    setup_style()
    epochs = [h["epoch"] for h in history]
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(24, 6))
    ax0.plot(epochs, [h["lr"] for h in history], marker="o", color="gray")
    ax0.set(xlabel="Epoch", ylabel="Learning rate", title="Learning rate")
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o")
    ax1.set(xlabel="Epoch", ylabel="Train loss", title="Train loss")
    ax2.plot(epochs, [h["val_f1_macro"] for h in history], marker="o", color="darkorange")
    ax2.set(xlabel="Epoch", ylabel="Val F1 macro", title="Val F1 macro")
    save(fig, f"{name}_history.png")


def main() -> None:
    """Train, pick the best epoch on val, and save val metrics and figures."""
    args = parse_args()
    set_seed(args.seed)
    rows = None
    if args.al_strategy is not None:
        rows = budget_rows(args.al_strategy, args.al_budget)
    loaders = make_loaders(args.size, args.batch_size, args.workers, args.limit,
                           args.channels, args.seed, args.label_frac, args.exclude, rows)
    arcface = args.loss == "arcface"
    model = WaferCNN(in_channels=args.channels, head="cosine" if arcface else "linear",
                     scale=args.scale)
    if args.init is not None:
        load_encoder(model, args.init)
    print(f"{count_params(model):,} parameters | device {get_device()} | "
          f"{len(loaders['train'].dataset):,} train / {len(loaders['val'].dataset):,} val wafers")

    weight = None if args.no_weights else class_weights(loaders["train"].dataset.labels)
    loss_fn = (ArcFaceLoss(args.scale, args.margin, weight) if arcface
               else nn.CrossEntropyLoss(weight=weight))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # Cosine decay: large steps early, small steps at the end so the weights settle
    scheduler = None if args.no_schedule else torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    history = fit(model, loaders, loss_fn, optimizer, args.name, args.epochs, args.patience, scheduler)

    y, probs = predict(model, loaders["val"], get_device())
    metrics = evaluate(y, probs.argmax(axis=1))
    print("Val:", summary_line(metrics))
    save_metrics({"split": "val", "config": vars(args), "history": history, **metrics}, args.name)
    plot_confusion(metrics["confusion_matrix"],
                   f"CNN ({args.name}) on val: F1 macro {metrics['f1_macro']:.3f}",
                   f"{args.name}_val_confusion.png")
    plot_history(history, args.name)


if __name__ == "__main__":
    main()
