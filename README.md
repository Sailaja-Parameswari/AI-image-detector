# AI-Generated Image Detector — Milestone 2 (Core Machine Learning)

**Student:** M. Sailaja Parameswari (A00099925) · University of Roehampton
**Module:** Deep Learning Applications

Telling apart **real photographs** and **AI-generated images** on the **CIFAKE** dataset
(real = CIFAR-10 photos, fake = Stable-Diffusion images; 120,000 images at 32×32, balanced 50/50).

## What this milestone delivers

A single notebook — **`AI-Image-Detector-Milestone2.ipynb`** — that runs top-to-bottom and contains, in order:

1. **Data loading & exploration** — class balance, sample images, quality checks (size, colour mode, corrupt files, duplicates).
2. **Preprocessing & augmentation** — each transform with a one-line reason.
3. **The split** — official `test/` held out; a stratified train/val split of `train/`, with a justification of why a random split is valid for this data.
4. **Baseline** — majority-class and a logistic-regression-on-pixels floor the deep model must beat.
5. **Model** — **EfficientNet-B0** (transfer learning), with architecture and pretrained-weights notes.
6. **Training loop** — validation monitoring, best-checkpoint saving, training curves.
7. **Fine-tuning experiments** — two configurations (feature extraction vs fine-tuning) recorded in a table.
8. **Preliminary validation results** — classification report, confusion matrix, ROC-AUC. **The test set is never touched.**

## The model: why EfficientNet-B0 instead of ResNet

Milestone 1 proposed a fine-tuned **ResNet-18**. For Milestone 2 the model was upgraded to
**EfficientNet-B0**, which reaches higher ImageNet accuracy than ResNet-18/34 while using far fewer
parameters (**≈5.3M vs ResNet-18's ≈11.7M**; Tan & Le, 2019). It is a stronger *and* lighter backbone —
a good fit for a detector that must later run on a laptop CPU in the Milestone 3 web app.

## How to run it

### On Google Colab (recommended — free GPU)
1. Upload `AI-Image-Detector-Milestone2.ipynb` to Colab.
2. `Runtime → Change runtime type → GPU`.
3. `Runtime → Restart and run all`. The first cells install packages and download CIFAKE from Kaggle
   via `kagglehub` automatically.
4. For the full dataset, set `N_PER_CLASS = None` in the **config** cell (section 0). For a quick pass,
   leave it at a few thousand.
5. Share the notebook as **Anyone with the link → Viewer**, and test the link in a private browser window.

### Locally
```bash
pip install torch torchvision scikit-learn matplotlib pandas pillow kagglehub
```
Point the notebook at a local CIFAKE copy by setting an environment variable before launching Jupyter
(the folder must contain `train/` and `test/`, each with `REAL/` and `FAKE/`):
```bash
set CIFAKE_DIR=C:\path\to\cifake          # Windows
export CIFAKE_DIR=/path/to/cifake         # macOS/Linux
```
Otherwise the notebook downloads CIFAKE from Kaggle automatically.

## Preliminary validation results (this CPU run)

Run settings: 4,000 images/class from `train/` (8,000 total), upsampled to 128×128, 5 epochs each config.

| Model | What trains | Best val accuracy | Val F1 |
|---|---|---|---|
| Baseline — majority class | — | 0.500 | — |
| Baseline — logistic regression on pixels | — | 0.647 | — |
| Config A — feature extraction | head only (2,562 params) | 0.828 | 0.812 |
| **Config B — fine-tuning** | **last block + head (1.13M params)** | **0.877** | **0.870** |

Best model (Config B) on the validation split: **accuracy 0.877, ROC-AUC 0.959**. The deep model beats both
baselines by a wide margin, and fine-tuning beats pure feature extraction — as expected. Scaling to the full
dataset on a Colab GPU is expected to approach the CIFAKE paper's ~90%+.

## Notes for the marker

- **This run was executed on a laptop CPU**, so `N_PER_CLASS` is set to a few thousand images per class to
  keep the notebook finishing top-to-bottom. All numbers are therefore **preliminary validation results**
  on a subset — exactly what Milestone 2 asks for. The architecture, split, training loop, checkpointing
  and experiment table are identical to the full-scale run; only the amount of data differs.
- **The official test set (`test/`) is deliberately left untouched** and is reserved for the final
  single evaluation in the report (Milestone 3 / Section on evaluation).

## Dataset

CIFAKE — Bird, J. J. & Lotfi, A. (2024). *CIFAKE: Image Classification and Explainable Identification of
AI-Generated Synthetic Images.* IEEE Access, vol. 12.
Kaggle: `kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images`
