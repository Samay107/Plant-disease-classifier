"""Shared dataset loading, original split rules and classification evaluation."""
import csv
import os
from hashlib import sha256
from random import Random

# Set these before importing datasets, as in the original preparation script.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

import numpy as np
import torch
from datasets import load_dataset
from torch import nn


def split_rows(rows):
    """Preserve source test rows; group Tiny validation by leaf ID, seed 42."""
    splits, leaves = list(rows["split"]), list(rows["leaf_id"])
    pool = [i for i, split in enumerate(splits) if split == "train"]
    test = [i for i, split in enumerate(splits) if split == "test"]
    training_ids, test_ids = {leaves[i] for i in pool}, {leaves[i] for i in test}
    if training_ids & test_ids:
        raise ValueError("A recorded leaf ID appears in both original splits.")
    validation_ids = set(Random(42).sample(sorted(training_ids), round(0.20 * len(training_ids))))
    return (rows.select([i for i in pool if leaves[i] not in validation_ids]),
            rows.select([i for i in pool if leaves[i] in validation_ids]), rows.select(test))


def full_splits(full, tiny):
    """Original Full split algorithm, including Tiny assignments and pixel exclusions."""
    tiny_train, tiny_val, _ = split_rows(tiny)
    splits, leaves = list(full["split"]), list(full["leaf_id"])
    pool = [i for i, split in enumerate(splits) if split == "train"]
    test = [i for i, split in enumerate(splits) if split == "test"]
    pool_ids, test_ids = {leaves[i] for i in pool}, {leaves[i] for i in test}
    val_ids, tiny_train_ids = set(tiny_val["leaf_id"]), set(tiny_train["leaf_id"])
    if pool_ids & test_ids or not (val_ids | tiny_train_ids) <= pool_ids:
        raise ValueError("The source datasets disagree on recorded leaf assignments.")
    candidates = sorted(pool_ids - val_ids - tiny_train_ids)
    extra = round(0.20 * len(pool_ids)) - len(val_ids)
    val_ids.update(Random(42).sample(candidates, extra))
    train = [i for i in pool if leaves[i] not in val_ids]
    val = [i for i in pool if leaves[i] in val_ids]
    print("Checking the pixels for duplicate photos across splits...", flush=True)
    fingerprints = [sha256(row["image"].convert("RGB").tobytes()).digest()
                    for row in full.select_columns("image")]
    test_photos = {fingerprints[i] for i in test}
    excluded_val = {leaves[i] for i in val if fingerprints[i] in test_photos}
    if excluded_val & set(tiny_val["leaf_id"]):
        raise ValueError("The shared Tiny benchmark overlaps with the Full test photos.")
    val = [i for i in val if leaves[i] not in excluded_val]
    held_out = test_photos | {fingerprints[i] for i in val}
    excluded_train = {leaves[i] for i in train if fingerprints[i] in held_out}
    clean_train = [i for i in train if leaves[i] not in excluded_train]
    print(f"Duplicate check excluded {len(train)-len(clean_train)} training images "
          f"and {sum(leaves[i] in excluded_val for i in pool)} validation images.", flush=True)
    return full.select(clean_train), full.select(val), full.select(test), tiny_val


def class_names(rows, expected_count=38):
    """Read the dataset's numeric label order without requiring an old model."""
    mapping = {}
    for index, name in zip(rows["class_idx"], rows["class_label"]):
        if index in mapping and mapping[index] != name:
            raise ValueError("One class index maps to conflicting names.")
        mapping[index] = name
    if set(mapping) != set(range(expected_count)):
        raise ValueError(f"Expected class indices 0 through {expected_count-1}.")
    names = [mapping[i] for i in range(expected_count)]
    if len(set(names)) != expected_count:
        raise ValueError("Class names must be unique.")
    return names


@torch.inference_mode()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    targets, predictions = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += loss_fn(outputs, labels).item() * len(labels)
        targets.extend(labels.cpu().tolist())
        predictions.extend(outputs.argmax(dim=1).cpu().tolist())
    if not targets:
        raise ValueError("Evaluation requires a nonempty dataset.")
    correct = sum(a == b for a, b in zip(targets, predictions))
    return total_loss / len(targets), correct / len(targets), targets, predictions


def evaluate_split(model, loader, device, names, folder):
    """Write confusion counts and per-class metrics for the selected checkpoint."""
    loss, accuracy, targets, predictions = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    matrix = np.zeros((len(names), len(names)), dtype=np.int64)
    np.add.at(matrix, (targets, predictions), 1)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual / predicted", *names])
        writer.writerows([name, *row.tolist()] for name, row in zip(names, matrix))
    with (folder / "per_class.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "images", "precision", "recall", "f1"])
        for i, name in enumerate(names):
            tp = int(matrix[i, i])
            support, predicted = int(matrix[i].sum()), int(matrix[:, i].sum())
            precision, recall = tp / max(predicted, 1), tp / max(support, 1)
            f1 = 2 * tp / max(support + predicted, 1)
            writer.writerow([name, support, precision, recall, f1])
    return dict(images=len(targets), correct=sum(a == b for a, b in zip(targets, predictions)),
                accuracy=accuracy, loss=loss)
