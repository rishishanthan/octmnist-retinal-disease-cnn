# OCTMNIST Retinal Disease Classification (PyTorch CNNs)

Two convolutional networks, trained from scratch, that classify retinal OCT scans from the [OCTMNIST](https://medmnist.com/) dataset (MedMNIST) into four classes: **CNV, DME, Drusen and Normal**.

## Results

| Model | Final validation accuracy | **Test accuracy** |
|---|---|---|
| Base CNN | 90.0% | **75.2%** |
| Improved CNN | 92.9% | **75.9%** |

The deeper network gains about 3 points on validation but less than 1 point on test. The large gap between validation and test is the main finding of this project (see [Why validation and test disagree](#why-validation-and-test-disagree)).

## Data

| Split | Images | Class counts (CNV / DME / Drusen / Normal) |
|---|---|---|
| Train | 97,477 | 33,484 / 10,213 / 7,754 / 46,026 |
| Validation | 10,832 | 3,721 / 1,135 / 862 / 5,114 |
| Test | 1,000 | 250 / 250 / 250 / 250 |

28×28 grayscale images, loaded with the `medmnist` package. Transforms: random horizontal flip, then normalization to mean 0.5 and std 0.5.

## Models

**Base CNN.** Three conv blocks (32 → 64 → 128 channels), each with BatchNorm and ReLU, max pooling after the first two, global average pooling, dropout 0.3, and a linear layer to 4 classes. Trained for 20 epochs with AdamW (learning rate 1e-3).

**Improved CNN.** Four conv blocks (32 → 64 → 128 → 256 channels) with BatchNorm and ReLU, max pooling after the first three, global average pooling, dropout 0.4, and a linear layer to 4 classes. Trained for 30 epochs with SGD (learning rate 0.01, momentum 0.9).

Both models use cross-entropy loss, batch size 64, and `ReduceLROnPlateau` on validation accuracy (factor 0.5, patience 3). Weights start from random initialization.

## Why validation and test disagree

The training and validation splits are heavily imbalanced: Normal and CNV make up about 81% of the images. The test split is perfectly balanced, at 250 images per class. A model that is strong on the two large classes scores well on validation, but on the balanced test set its weaker recall on DME and Drusen counts four times as much. The confusion matrices in the notebook show where the errors land.

Next steps that address this directly: class-weighted loss or a weighted sampler, per-class recall and macro-F1 alongside accuracy, and choosing the checkpoint on a balanced validation subset.

## Known limitations

- The notebook defines a 64×64 resize with random rotation for the improved model, but the data loaders were built earlier with the 28×28 transform and were not rebuilt. Both models therefore trained on 28×28 images.
- The random horizontal flip is part of the shared transform, so it is also applied to validation and test images.
- Results come from a single run with no fixed seed.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook octmnist-retinal-disease-cnn.ipynb
```

Run all cells in order. The improved model's weights are saved in `weights/`.
