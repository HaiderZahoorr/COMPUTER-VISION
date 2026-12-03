# Lab 13 – Part 01: Vision Transformer (ViT) vs. CNN

**Inductive Bias, Patch Shuffling & Self-Attention Dynamics**

A PyTorch experiment that compares a small **CNN** with a **Mini Vision Transformer (Mini-ViT)** on a 4-class CIFAR-10 subset, and tests how each model reacts when the global layout of test images is destroyed by **patch shuffling**.

- **Author:** Haider – BS Artificial Intelligence, COMSATS University Islamabad, Wah Campus
- **Registration No.:** FA23-BAI-015 (personalisation digits d1 = 1, d2 = 5)
- **Notebook:** `Lab_13_Part_01_ViT_vs_CNN_015.ipynb`

---

## Objective

CNNs build in a strong *inductive bias* (local receptive fields, weight sharing), while ViTs rely on self-attention and positional embeddings to learn spatial structure from data. This lab asks:

> If we cut each test image into blocks and randomly rearrange them, which model loses more accuracy?

## What the notebook does

1. Builds a **balanced 4-class CIFAR-10 subset**: Airplane, Automobile, Bird, Cat.
   - 2,000 training images (500 per class) and 500 test images (125 per class).
2. Trains **Model A (CNN)** and **Model B (Mini-ViT)** on the original training images for **10 epochs**.
3. Creates a **patch-shuffled test set**: every test image is split into a 4 × 4 grid (16 blocks of 8 × 8 pixels) and the blocks are randomly permuted (the identity permutation is rejected).
4. Evaluates both models on the original and shuffled test sets.
5. Reports parameters, training time, accuracies, accuracy drop, plots, and an interpretation.

## Reproducibility

The random seed is derived from the registration number:

```
random_seed = (d1 × 10) + d2 = (1 × 10) + 5 = 15
```

The same seed controls the image selection, batch order, weight initialisation and block permutations. Deterministic cuDNN/cuBLAS settings are enabled, so results are repeatable on the same hardware and library versions (timings and small numerical differences may vary across machines).

## Models

### Model A – Standard CNN (101,444 parameters)

Three blocks of `Conv2d(3×3) → ReLU → MaxPool(2)` with 32, 64 and 128 channels, followed by `Flatten → Linear(2048 → 4)`.

### Model B – Mini-ViT (20,964 parameters)

| Setting | Value |
|---|---|
| Input | 32 × 32 × 3 |
| Patch size | 4 × 4 pixels → 64 tokens (+1 `[CLS]` token) |
| Embedding dimension | 32 |
| Encoder blocks | 2 (pre-norm) |
| Attention heads | 2 |
| MLP hidden size | 64 (GELU) |
| Positional information | Learnable positional embeddings |
| Classification | Linear head on the `[CLS]` token |

> **Note:** the two "4 × 4"s are different things. The *corruption grid* is 4 × 4 blocks of 8 × 8 pixels (test-time only). The *ViT patches* are 4 × 4 pixels (part of the model). Each shuffled block therefore contains exactly 4 complete ViT patches.

## Training setup (identical for both models)

| Item | Value |
|---|---|
| Loss | CrossEntropyLoss |
| Optimizer | Adam, lr = 0.001 |
| Batch size | 64 |
| Epochs | 10 |
| Augmentation | None |
| Preprocessing | `ToTensor` + CIFAR-10 mean/std normalisation |

## Results

Results from the run saved in the notebook (CPU, PyTorch 2.14.1):

| Evaluation Metric | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 101,444 | 20,964 |
| Training Time (10 Epochs) | 39.15 s | 25.70 s |
| Final Training Accuracy (%) | 86.00 | 67.95 |
| Accuracy on Original Test Set (%) | 77.60 | 63.00 |
| Accuracy on Patch-Shuffled Test Set (%) | 46.60 | 62.00 |
| **Accuracy Drop (pp)** | **31.00** | **1.00** |

Chance level for 4 balanced classes is 25%.

### Key observations

- The CNN is more accurate on the original images (77.60% vs 63.00%), which fits the small-data setting: its built-in locality bias helps when there are only 2,000 training images and no pre-training.
- Shuffling hurts the CNN far more (−31.00 pp) than the Mini-ViT (−1.00 pp). On shuffled images the Mini-ViT (62.00%) ends up well ahead of the CNN (46.60%).
- The CNN flattens its final 4 × 4 feature map into the linear head, so it still depends on where features appear and is not position-invariant.
- The Mini-ViT's small drop suggests it relies mostly on local patch content and colour/texture statistics rather than on the exact global arrangement of parts.
- The Mini-ViT has about 4.8× fewer parameters and trained faster on CPU.

> These numbers come from one run with a single seed. Other hardware or library versions can change them, so re-run the notebook and report your own table.

## How to run

### Google Colab (recommended)

1. Upload the notebook to Colab.
2. Choose **Runtime → Change runtime type → T4 GPU** (CPU also works, only slower).
3. Choose **Runtime → Run all**.

No `pip install` cell is needed; Colab already provides everything below.

### Local

```bash
pip install torch torchvision numpy pandas matplotlib jupyter
jupyter notebook Lab_13_Part_01_ViT_vs_CNN_015.ipynb
```

CIFAR-10 (~170 MB) is downloaded automatically into `./data` on the first run.

## Requirements

- Python 3.9+
- PyTorch, torchvision
- NumPy, pandas, matplotlib
- Jupyter / Google Colab

## Output files

Running the notebook generates:

| File | Contents |
|---|---|
| `lab13_results_table.csv` | Final comparison table |
| `lab13_training_curves.png` | Training loss and accuracy per epoch for both models |
| `lab13_original_vs_shuffled.png` | Bar chart of original vs. shuffled test accuracy |

## Notebook structure

1. Setup and imports
2. Personalisation and random seed
3. Dataset preparation (balanced CIFAR-10 subset)
4. Patch-shuffled test set
5. Model A – CNN
6. Model B – Mini-ViT
7. Training
8. Evaluation on original and shuffled test sets
9. Results table
10. Visualisations
11. Empirical interpretation
12. Final results summary
