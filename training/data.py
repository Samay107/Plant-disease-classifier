"""Adapt disease dataset rows for PyTorch's DataLoader."""
from torch.utils.data import Dataset
from backend.preprocessing import make_transform, prepare_image


class DiseaseDataset(Dataset):
    def __init__(self, rows, training=False):
        self.rows = rows
        self.transform = make_transform(training)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return prepare_image(row["image"], self.transform), row["class_idx"]
