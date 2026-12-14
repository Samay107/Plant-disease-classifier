"""Combine cached source images using a reproducible, editable JSON manifest.

Labels inferred from source categories are provisional, not human ground truth.
No images are exported and no disease-model splits/checkpoints are changed.
"""
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageOps
from datasets import DatasetDict, concatenate_datasets

from training.utils import load_dataset, split_rows
from training.kaggle_source import load_kaggle_candidates, URL, ARCHIVE_SHA256, NEGATIVE_CLASSES
from backend.paths import ROOT, DATA

MANIFEST = DATA / "leaf_data_manifest.json"
SOURCES = {
    "village": {"id": "geraldmc/plantvillage-tiny", "revision": "67dd64021a806e3f9238b805bd948d8bd1a3bf41"},
    "doc": {"id": "geraldmc/plantdoc-full", "revision": "bd2f049c3900606ab5713ac08cc750d52a503eb9"},
    "objects": {"id": "ezzzio/random-images", "provider": "kaggle", "version": 1,
                "url": URL, "sha256": ARCHIVE_SHA256},
}


def source_rows(sources):
    return {key: load_kaggle_candidates(value) if value.get("provider") == "kaggle"
            else load_dataset(value["id"], revision=value["revision"], split="train")
            for key, value in sources.items()}


def fingerprint(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    exact = sha256(str(image.size).encode() + image.tobytes()).hexdigest()
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    perceptual = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
    return exact, perceptual


def build_manifest():
    if MANIFEST.exists():
        raise FileExistsError("Manifest already exists. Preserve it; rename it before rebuilding.")
    datasets = source_rows(SOURCES)
    village = datasets["village"].add_column("source_index", list(range(len(datasets["village"]))))
    train, validation, test = split_rows(village)
    records = []
    for split, rows in zip(["train", "validation", "test"], [train, validation, test]):
        for index, leaf, category in zip(rows["source_index"], rows["leaf_id"], rows["class_label"]):
            records.append(dict(source="village", index=index, label=1, split=split,
                                group_id=f"village:{leaf}", original_label=category))

    # The existing field benchmark remains held out, including its development images.
    benchmark = ROOT / "field_benchmark" / "manifest.json"
    held_out_doc = set()
    if benchmark.exists():
        old = json.loads(benchmark.read_text())
        if old["revision"] != SOURCES["doc"]["revision"]:
            raise ValueError("Field benchmark and PlantDoc revisions differ.")
        held_out_doc = {row["index"] for row in old["images"]}
    doc = datasets["doc"]
    groups = defaultdict(list)
    for i, (split, name, category) in enumerate(zip(doc["split"], doc["filename"], doc["class_label"])):
        groups[category].append((i, split, name))
    for category, values in sorted(groups.items()):
        pool = sorted({name for i, split, name in values if split == "train"})
        val_names = set(Random(42).sample(pool, round(0.2 * len(pool))))
        for i, original_split, name in values:
            split = "test" if original_split == "test" else "train"
            if split == "train" and (name in val_names or i in held_out_doc):
                split = "validation"
            records.append(dict(source="doc", index=i, label=1, split=split,
                                group_id=f"doc:{name}", original_label=category))

    objects = datasets["objects"]
    for category in sorted(NEGATIVE_CLASSES):
        indices = [i for i, label in enumerate(objects["category"]) if label == category]
        if not indices:
            raise ValueError(f"Missing negative category: {category}")
        Random(42).shuffle(indices)
        # Only labelled Kaggle training rows are eligible. Its unlabelled test is unused.
        # Reserve independent binary validation/test sets from the eligible pool.
        train_end, val_end = round(0.70 * len(indices)), round(0.85 * len(indices))
        for position, i in enumerate(indices):
            split = "train" if position < train_end else "validation" if position < val_end else "test"
            records.append(dict(source="objects", index=i, label=0, split=split,
                                group_id=f"objects:{objects[i]['filename']}", original_label=category))

    print("Checking exact and near-duplicate images; held-out splits take priority...", flush=True)
    for n, row in enumerate(records):
        row["sha256"], row["dhash"] = fingerprint(datasets[row["source"]][row["index"]]["image"])
        if n % 10000 == 0:
            print(f"Fingerprinted {n}/{len(records)}", flush=True)

    # Exclude whole groups from earlier splits instead of moving test photos into training.
    kept, excluded = [], []
    held_groups, held_exact = set(), set()
    held_hashes = np.array([], dtype=np.uint64)
    for split in ["test", "validation", "train"]:
        rows = [row for row in records if row["split"] == split]
        bad_groups = set()
        for row in rows:
            near = len(held_hashes) and np.any(np.bitwise_count(held_hashes ^ np.uint64(row["dhash"])) <= 2)
            if row["group_id"] in held_groups or row["sha256"] in held_exact or near:
                bad_groups.add(row["group_id"])
        clean = [row for row in rows if row["group_id"] not in bad_groups]
        excluded.extend(row for row in rows if row["group_id"] in bad_groups)
        kept.extend(clean)
        held_groups.update(row["group_id"] for row in clean)
        held_exact.update(row["sha256"] for row in clean)
        held_hashes = np.array([row["dhash"] for row in kept], dtype=np.uint64)

    for row in kept:
        row["reviewed"] = False
    summary = {split: dict(Counter(f"{r['source']} / label {r['label']}" for r in kept if r["split"] == split))
               for split in ["train", "validation", "test"]}
    manifest = dict(version=2, seed=42, sources=SOURCES,
                    labels={"0": "non_leaf", "1": "leaf"},
                    label_status="provisional source-derived labels; individual review pending",
                    near_duplicate_threshold=2, excluded_count=len(excluded), summary=summary, images=kept)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Excluded {len(excluded)} overlaps. Saved {MANIFEST}", flush=True)


def load_combined_dataset(path=MANIFEST):
    """Reconstruct one DatasetDict from cached images and the small manifest."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    sources = source_rows(manifest["sources"])
    combined = DatasetDict()
    for split in ["train", "validation", "test"]:
        parts = []
        for source, dataset in sources.items():
            rows = [r for r in manifest["images"] if r["source"] == source and r["split"] == split]
            if not rows:
                continue
            part = dataset.select([r["index"] for r in rows]).select_columns("image")
            for name in ["label", "group_id", "source", "original_label"]:
                part = part.add_column(name, [r[name] for r in rows])
            parts.append(part)
        combined[split] = concatenate_datasets(parts)
    return combined


if __name__ == "__main__":
    build_manifest()
