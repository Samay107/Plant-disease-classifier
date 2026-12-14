"""Regression checks for helpers formerly imported from deleted scripts."""
import csv
import io
import tempfile
import unittest
from pathlib import Path

import torch
from datasets import Dataset, Features, Image as ImageFeature, Value, concatenate_datasets
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset
from training.utils import class_names, evaluate_split, full_splits, split_rows


def example_rows():
    photos = []
    for i in range(25):
        buffer = io.BytesIO()
        Image.new("RGB", (4, 4), (i, i, i)).save(buffer, format="PNG")
        photos.append({"bytes": buffer.getvalue(), "path": None})
    return Dataset.from_dict(dict(image=photos, leaf_id=list(range(25)),
                                  split=["train"] * 20 + ["test"] * 5),
                             features=Features({"image": ImageFeature(), "leaf_id": Value("int64"),
                                                "split": Value("string")}))


class TrainingHelperTests(unittest.TestCase):
    def test_full_splits_preserve_tiny_and_original_test(self):
        full = example_rows()
        tiny = full.select([0, 1, 2, 3, 4, 20])
        tiny_train, tiny_val, _ = split_rows(tiny)
        train, val, test, _ = full_splits(full, tiny)
        self.assertEqual((len(train), len(val), len(test)), (16, 4, 5))
        self.assertEqual(list(test["leaf_id"]), [20, 21, 22, 23, 24])
        self.assertTrue(set(tiny_train["leaf_id"]) <= set(train["leaf_id"]))
        self.assertTrue(set(tiny_val["leaf_id"]) <= set(val["leaf_id"]))
        self.assertFalse(set(train["leaf_id"]) & set(val["leaf_id"]))

    def test_duplicate_test_photo_excludes_training_leaf(self):
        full = example_rows()
        # Same pixels as a held-out image, but a different recorded leaf ID.
        photo = full.cast_column("image", ImageFeature(decode=False))[20]["image"]
        duplicate = Dataset.from_dict({"image": [photo], "leaf_id": [1], "split": ["train"]},
                                      features=full.features)
        full = concatenate_datasets([full, duplicate])
        tiny = full.select([0, 1, 2, 3, 4, 20])
        train, _, _, _ = full_splits(full, tiny)
        self.assertNotIn(1, train["leaf_id"])

    def test_class_names_follow_ids_not_row_order(self):
        self.assertEqual(class_names({"class_idx": [1, 0, 1], "class_label": ["B", "A", "B"]}, 2), ["A", "B"])
        with self.assertRaises(ValueError):
            class_names({"class_idx": [0, 0], "class_label": ["A", "B"]}, 2)

    def test_evaluation_reports_known_confusion_counts(self):
        logits = torch.tensor([[5., 0.], [0., 5.], [0., 5.]])
        loader = DataLoader(TensorDataset(logits, torch.tensor([0, 0, 1])), batch_size=2)
        with tempfile.TemporaryDirectory() as directory:
            result = evaluate_split(torch.nn.Identity(), loader, torch.device("cpu"), ["A", "B"], Path(directory))
            self.assertEqual(result["correct"], 2)
            self.assertAlmostEqual(result["accuracy"], 2/3)
            with (Path(directory) / "confusion_matrix.csv").open() as file:
                rows = list(csv.reader(file))
            self.assertEqual(rows[1:], [["A", "1", "1"], ["B", "0", "1"]])


if __name__ == "__main__":
    unittest.main()
