# Plant Disease Classifier

A web application that detects leaf presence in a photograph and predicts the plant species and disease using custom CNNs trained from scratch.

**Built with:** Python, PyTorch, Flask, HTML, CSS and JavaScript.

## Features

- Leaf detection before disease classification.
- Predictions across 38 PlantVillage plant-and-condition categories.
- Top-three predictions with model scores.
- JPEG, PNG and WebP uploads up to 10 MB.
- Shared image preprocessing and inference for the website and terminal.
- GPU-supported training, saved checkpoints and evaluation reports.

## Setup

Use Python 3.12 and run commands from the project folder.

### New environment

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Existing environment

```powershell
.\venv\Scripts\Activate.ps1
```

`requirements.txt` records the tested dependencies, including CUDA-enabled PyTorch. Website inference runs on CPU, while training uses CUDA when available. Flask serves both the frontend and API.

### Model checkpoints

Place these trained model files at the following paths:

| Purpose | Checkpoint |
| --- | --- |
| Leaf detection | `artifacts/leaf/20261214_122322_171677/best_model.pt` |
| Plant and disease prediction | `artifacts/residual/20261213_190643_097368/best_model.pt` |

Checkpoints are stored locally and excluded from Git, so copy them separately into a new checkout. `backend/paths.py` selects the deployed models. Each training run saves its own checkpoint, allowing a new model to be selected deliberately after evaluation.

## Run the website

```powershell
python app.py
```

Open **http://127.0.0.1:5000**, upload a photograph and select **Analyze photograph**. Stop the server with `Ctrl+C` before restarting it after code changes.

The application processes uploaded photographs for prediction without persisting them.

## How prediction works

1. Correct the image orientation, convert it to RGB and resize it to **128 x 128**.
2. Run the binary leaf CNN to produce a leaf-presence score.
3. If the score is below **0.5**, ask for another leaf photograph and skip disease classification.
4. For accepted images, run the residual CNN and display the three highest-scoring plant-and-condition predictions.

The deployed leaf model uses its **epoch 3** checkpoint; the disease model uses **epoch 4**. Both were trained from scratch. Model definitions are in `backend/models/`, shared transforms in `backend/preprocessing.py`, and the prediction pipeline in `backend/inference.py`.

For layer dimensions and explanations of convolution, batch normalization and residual connections, read [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Folder guide

| Folder | Purpose |
| --- | --- |
| `frontend/` | HTML templates, CSS and browser JavaScript |
| `backend/` | Flask routes, inference, preprocessing and CNN definitions |
| `training/` | Training, dataset loading and evaluation helpers |
| `data/` | Saved image references, labels and split assignments |
| `artifacts/` | Checkpoints, training histories, metrics and plots |
| `tests/` | Inference, data-splitting and evaluation checks |
| `docs/` | Architecture explanation |

Shared training functions are in `training/utils.py`. The backend uses the shared preprocessing module independently of the training entry points.

## Datasets

The disease classifier trains on [PlantVillage Full](https://huggingface.co/datasets/geraldmc/plantvillage-full).

The binary leaf detector combines the following sources. Its binary targets are derived from source categories: **1 = leaf**, **0 = non-leaf**.

| Source | Assigned label | Images retained |
| --- | ---: | ---: |
| [PlantVillage Tiny](https://huggingface.co/datasets/geraldmc/plantvillage-tiny) | 1 | 1,900 |
| [PlantDoc Full](https://huggingface.co/datasets/geraldmc/plantdoc-full) | 1 | 2,537 |
| [Kaggle random images](https://www.kaggle.com/datasets/ezzzio/random-images), selected categories | 0 | 2,125 |

Selected Kaggle categories are airplane, candle, jacket and snowman.

`data/leaf_data_manifest.json` records the selected images, source versions, labels and split assignments:

| Split | Images |
| --- | ---: |
| Training | 4,304 |
| Validation | 1,327 |
| Testing | 931 |

The manifest supports repeatable training using saved assignments, related-leaf grouping and duplicate screening. Source images stay in Hugging Face's cache; the manifest stores references and labels. Each leaf-training run saves a copy alongside its checkpoint.

## Training

Run package entry points with `-m` from the repository root:

```powershell
python -m training.train_leaf --epochs 5
python -m training.train_residual --epochs 4 --device auto
```

**Leaf CNN:** batch size 16, Adam learning rate 0.0003, weight decay 0.0001 and online augmentation. Each epoch draws **2,974 images with replacement**, approximately balanced between the two classes. Balanced validation loss selects the checkpoint, and the selected model is evaluated on the complete held-out test set.

**Residual CNN:** cross-entropy loss, OneCycle learning-rate scheduling, gradient clipping and CUDA mixed precision when available. The `--lr` argument specifies the peak learning rate. Dataset class indices determine the output class order.

Runs are saved under `artifacts/leaf/` and `artifacts/residual/`, including checkpoints, histories and evaluation reports. Preserve each run's dataset metadata and use validation data for model selection.

## Recorded test results

| Model | Parameters | Test set | Accuracy |
| --- | ---: | --- | ---: |
| Residual disease CNN, epoch 4 | 1,682,502 | PlantVillage Full, 38 classes | **97.06%** |
| Binary leaf CNN, epoch 3 | 23,761 | Combined binary dataset, source-derived labels | **98.17%** |

The residual model correctly classified **10,626 of 10,948** PlantVillage test images.

On the binary test set, the leaf model accepted **599 of 612 labelled leaves** and rejected **315 of 319 labelled non-leaf images**, with **98.31% balanced accuracy**. These are the recorded results for each model's respective test task.

Detailed evidence is saved with the models: leaf `test.json`, residual `summary.json`, training histories and confusion/per-class reports.

## Tests and terminal usage

```powershell
python -m unittest discover -s tests -v
python -m backend.cli "path\to\photo.jpg"
```

Nine local tests passed during repository integration, covering frontend serving, inference behavior, grouped splits, duplicate exclusion, class ordering and evaluation metrics. Checkpoint integration tests run when the local weights are available. GitHub Actions is configured to run the project checks; the recorded verification above is from local execution.

## API and development

The frontend sends a multipart file field named `image` to **`POST /predict`**. A processed image returns HTTP 200 with the leaf score and either disease predictions or a leaf-check message. Invalid images return 400; oversized requests return 413. Flask serves the page and `/static/` assets from the same origin.

Use the existing environment, keep training and inference transforms consistent, and retain dataset assignments and evaluation reports when updating models. `.gitignore` excludes environments, credentials, caches and model binaries. Dataset and image terms remain those of their sources.

This README contains setup, usage and the current project status. The [architecture guide](docs/ARCHITECTURE.md) contains the detailed model explanations.
