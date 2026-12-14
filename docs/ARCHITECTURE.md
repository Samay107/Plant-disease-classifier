# Architecture and inference

The pipeline in `backend/inference.py` is shared by the website and `backend/cli.py`. It loads models once per process, applies their evaluation transforms and checks their stored class mappings. No training or augmentation runs during prediction.

```mermaid
flowchart LR
    A[Uploaded image] --> B[EXIF orientation and RGB]
    B --> C[Leaf CNN: 128 by 128]
    C --> D{Leaf score at least 0.5?}
    D -- No --> E[Ask for another photo]
    D -- Yes --> F[Residual disease CNN]
    F --> G[Top three plant and condition scores]
```

## Image tensors

An RGB pixel has red, green and blue values. `ToTensor()` scales ordinary 8-bit image values from 0–255 to 0–1 and places channels first. Both models take `(B, 3, 128, 128)`, where `B` is batch size. `unsqueeze(0)` gives a single photograph a batch dimension: `(3,128,128)` becomes `(1,3,128,128)`.

EXIF correction respects camera orientation before resizing. Square resizing is simple but can distort the original aspect ratio. No ImageNet mean/std normalization is used: inference matches the pixel scaling used during training.

## Binary leaf CNN — 23,761 trainable parameters

| Operation | Output shape |
| --- | --- |
| Input | B × 3 × 128 × 128 |
| Conv 3→16, batch norm, ReLU | B × 16 × 128 × 128 |
| Max pool 2×2 | B × 16 × 64 × 64 |
| Conv 16→32, batch norm, ReLU | B × 32 × 64 × 64 |
| Max pool 2×2 | B × 32 × 32 × 32 |
| Conv 32→64, batch norm, ReLU | B × 64 × 32 × 32 |
| Max pool 2×2 | B × 64 × 16 × 16 |
| Adaptive average pool 1×1 | B × 64 × 1 × 1 |
| Flatten, linear 64→1, squeeze final axis | B logits |

Convolutions use kernel 3×3, stride 1 and padding 1; they preserve height and width. Each filter learns a pattern such as edges, texture or combinations of earlier patterns. Max pooling uses stride 2 and halves spatial dimensions. Global average pooling averages each learned feature map **after** convolution, reducing parameters in the final layer.

The final layer returns a raw score, or **logit**, `z`. Sigmoid maps it into a score between zero and one: `1 / (1 + exp(-z))`. The saved decision threshold is 0.5. This score is not a calibrated guarantee that a real leaf is present.

Training uses `BCEWithLogitsLoss`, which safely combines sigmoid and binary cross-entropy. `1` means visible leaf, whether healthy or diseased; `0` means non-leaf. The gate does not locate or crop the leaf.

## Residual disease CNN — 1,682,502 trainable parameters

| Operation | Output shape |
| --- | --- |
| Input | B × 3 × 128 × 128 |
| Conv 3→32, batch norm, ReLU, max pool | B × 32 × 64 × 64 |
| Conv 32→64, batch norm, ReLU, max pool | B × 64 × 32 × 32 |
| Residual block, two 64-channel convolutions | B × 64 × 32 × 32 |
| Conv 64→128, batch norm, ReLU, max pool | B × 128 × 16 × 16 |
| Conv 128→256, batch norm, ReLU, max pool | B × 256 × 8 × 8 |
| Residual block, two 256-channel convolutions | B × 256 × 8 × 8 |
| Adaptive average pool 2×2 | B × 256 × 2 × 2 |
| Flatten | B × 1,024 |
| Linear 1,024→38 | B × 38 logits |

All eight convolutions use 3×3 kernels, stride 1, padding 1 and no bias because batch normalization follows. The pooling in the four main blocks halves each spatial dimension. Residual blocks preserve shape, allowing elementwise addition: `output = ReLU(F(x) + x)`. `F(x)` is the output of two convolutions with normalization. The shortcut gives gradients a more direct path and allows the block to learn a correction to its input.

The 38 outputs correspond to the checkpoint's ordered PlantVillage labels. A label such as `Apple___Apple_scab` supplies both the plant and condition; these are not separately trained output heads. Softmax computes `exp(logit_i) / sum(exp(logit_j))`, producing 38 scores summing to one. `topk(3)` selects the largest three. Unknown diseases still compete among known classes; a high score is not evidence that the image belongs to a supported class.

## Why normalization, activation and evaluation mode matter

- **ReLU:** replaces negative values with zero, enabling nonlinear feature combinations.
- **Batch normalization:** uses batch statistics during training and saved running statistics during evaluation. It has learned scale/offset parameters.
- **`model.eval()`:** switches batch normalization to those saved statistics. It does not by itself disable gradients.
- **`torch.inference_mode()`:** avoids recording the gradient graph because prediction does not update weights.
- **Adam:** updates parameters using gradient estimates and adaptive per-parameter step sizes. Backpropagation calculates how each parameter contributes to loss.
- **Weight decay:** discourages unnecessarily large weights. Both current pipelines also use augmentation; neither current architecture has dropout.

## Training transformations and selection

The leaf model uses online horizontal flips and mild brightness/contrast changes. It avoids random crops, which could remove the only leaf and invalidate the label. The disease model additionally uses reflected padding, small rotations, center cropping and mild saturation changes. These operations create variation while loading batches; extra transformed images are not saved.

Training augmentation is disabled during validation, testing and prediction. A validation set selects the checkpoint. A separate test set measures the selected checkpoint; it must not be reused to tune thresholds or training settings. Leaf checkpoint selection uses balanced validation loss because its two classes have different counts. Residual training uses cross-entropy for 38 classes, OneCycleLR, gradient clipping and CUDA mixed precision where available.

The architecture itself cannot eliminate dataset mismatch. Different backgrounds, resolutions, crops and unknown species remain important limitations. Passing the leaf gate only allows disease classification to run; it does not verify that classification.
