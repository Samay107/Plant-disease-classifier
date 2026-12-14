"""Read Kaggle v1 directly from a cached ZIP, without exporting image folders."""
import csv
import io
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from datasets import Dataset, DownloadConfig, DownloadManager, Features, Image, Value

URL = "https://www.kaggle.com/api/v1/datasets/download/ezzzio/random-images?datasetVersionNumber=1"
ARCHIVE_SHA256 = "aca644cef893d0dc57ec5add981f7d6ee3527517b9488bbc81ae46bd32319fb0"
NEGATIVE_CLASSES = {"Airplane", "Candle", "Jacket", "Snowman"}


def image_records(archive):
    with ZipFile(archive) as zipped:
        labels = csv.DictReader(io.StringIO(zipped.read("dataset/train.csv").decode("utf-8-sig")))
        for row in sorted(labels, key=lambda r: r["Image"]):
            if row["Class"] in NEGATIVE_CLASSES:
                filename = "dataset/train/" + row["Image"]
                yield {"image": {"bytes": zipped.read(filename), "path": None},
                       "filename": filename, "category": row["Class"]}


def load_kaggle_candidates(source):
    try:
        archive = DownloadManager(download_config=DownloadConfig(local_files_only=True)).download(source["url"])
    except FileNotFoundError:
        archive = DownloadManager().download(source["url"])
    digest = sha256(Path(archive).read_bytes()).hexdigest()
    if digest != source["sha256"]:
        raise ValueError("Kaggle archive changed; review it before rebuilding the dataset.")
    return Dataset.from_generator(image_records, gen_kwargs={"archive": archive},
                                  features=Features({"image": Image(), "filename": Value("string"),
                                                     "category": Value("string")}))
