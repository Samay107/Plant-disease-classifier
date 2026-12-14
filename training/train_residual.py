"""Train ResidualCNN with OneCycleLR, gradient clipping and CUDA AMP."""

import argparse
import csv
import json
from datetime import datetime
from random import seed
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from backend.models.residual_cnn import ResidualCNN
from backend.paths import ARTIFACTS
from training.data import DiseaseDataset
from training.utils import full_splits, load_dataset, evaluate_split, evaluate, class_names


def train_epoch(model, loader, loss_fn, optimizer, device, scheduler, scaler, max_norm):
    model.train()
    use_amp = scaler.is_enabled()
    total_loss = 0.0
    correct = 0
    total = 0
    skipped = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
            loss = loss_fn(outputs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)

        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        # AMP can skip the optimizer update if gradients contain inf or NaN.
        # Advance OneCycleLR only after a successful optimizer update.
        if scaler.get_scale() >= old_scale:
            scheduler.step()
        else:
            skipped += 1

        total_loss += loss.detach().item() * labels.size(0)
        correct += (outputs.detach().argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Peak learning rate for OneCycleLR")
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-augmentation", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    if not 0 < args.lr < float("inf"):
        parser.error("learning rate must be finite and positive")
    if not 0 < args.clip_norm < float("inf"):
        parser.error("clip norm must be finite and positive")
    torch.manual_seed(42)
    seed(42)
    torch.set_num_threads(4)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    selected_device = args.device
    if selected_device == "auto":
        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected_device)
    pin_memory = device.type == "cuda"
    print("Training device", torch.cuda.get_device_name(device) if pin_memory else "CPU", flush=True)
    use_amp = pin_memory and not args.no_amp
    print("Mixed precision:", use_amp, flush=True)
    tiny = load_dataset("geraldmc/plantvillage-tiny", split="train")
    full = load_dataset("geraldmc/plantvillage-full", split="train")
    names = class_names(full)
    if any(names[i] != label for i, label in zip(tiny["class_idx"], tiny["class_label"])):
        raise ValueError("Tiny and Full dataset class orders differ.")
    train, val, test, _ = full_splits(full, tiny)
    train_loader = DataLoader(DiseaseDataset(train, not args.no_augmentation),
                              batch_size=args.batch_size, shuffle=True, pin_memory=pin_memory)
    val_loader = DataLoader(DiseaseDataset(val), batch_size=16, pin_memory=pin_memory)
    test_loader = DataLoader(DiseaseDataset(test), batch_size=16, pin_memory=pin_memory)
    model = ResidualCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.3,
        anneal_strategy="cos",
        div_factor=25.0,
        final_div_factor=10000.0,
        cycle_momentum=False
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
    folder = ARTIFACTS / "residual" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    print("Results folder", folder, "| training batch size", args.batch_size, flush=True)
    print("Initial LR:", optimizer.param_groups[0]["lr"], "| Peak LR:", args.lr, flush=True)
    best_loss = float("inf")
    started = perf_counter()
    with (folder / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
                         "lr_end", "amp_skipped_steps"])
        for epoch in range(1, args.epochs + 1):
            loss, acc, skipped = train_epoch(
                model, train_loader, loss_fn, optimizer, device,
                scheduler, scaler, args.clip_norm
            )
            val_loss, val_acc, _, _ = evaluate(model, val_loader, loss_fn, device)
            current_lr = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch, loss, acc, val_loss, val_acc, current_lr, skipped])
            file.flush()
            print(f"Epoch {epoch} | training {acc:.2%} | validation {val_acc:.2%} "
                  f"| val loss {val_loss:.4f} | LR {current_lr:.3e} | skipped {skipped}", flush=True)
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(dict(architecture="ResidualCNN", weights=model.state_dict(),
                                optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                                scaler=scaler.state_dict(), classes=names, epoch=epoch,
                                val_loss=val_loss, val_accuracy=val_acc, input_size=128,
                                preprocessing="RGB, EXIF transpose, bilinear square resize, divide by 255",
                                augmentation=not args.no_augmentation, seed=42,
                                batch_size=args.batch_size, lr=current_lr, max_lr=args.lr, weight_decay=0.0001,
                                lr_scheduler="OneCycleLR", clip_norm=args.clip_norm, amp=use_amp,
                                device=str(device), torch_version=str(torch.__version__),
                                channels=[32, 64, 128, 256]),
                           folder / "best_model.pt")
    selected = torch.load(folder / "best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(selected["weights"])
    result = evaluate_split(model, test_loader, device, names, folder / "test")
    result.update(selected_epoch=selected["epoch"],
                  batch_size=args.batch_size,
                  device=str(device),
                  max_lr=args.lr,
                  lr_scheduler="OneCycleLR",
                  clip_norm=args.clip_norm,
                  amp=use_amp,
                  parameters=sum(p.numel() for p in model.parameters()),
                  seconds=perf_counter() - started,
                  baseline_test_accuracy=0.8700219218122032)
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    print(folder)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
