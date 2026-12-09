# Milestone 3 — Application and Deployment

**Project:** AI-Generated Image Detector
**Student:** M. Sailaja Parameswari (A00099925)
**Module:** Deep Learning Applications — University of Roehampton

> **Purpose.** To prove the trained model works *outside* the notebook. A fine-tuned
> **EfficientNet-B0** classifier is exported to disk and served by a small Flask web app that runs on a
> laptop CPU. A user uploads any image and the app returns a **Real vs AI** verdict with a confidence
> score. (This Markdown file mirrors the Word document `MILESTONE3_Deployment.docx`, which is the
> report-ready version with the figures.)

---

## Model deployed

The app deploys a fine-tuned **EfficientNet-B0** — the same architecture chosen in Milestone 2, where it
beat every baseline (majority class, logistic regression on raw pixels, and a deliberately strong frozen
ResNet-18 feature extractor). For deployment the network was fine-tuned on **full-resolution** real
photographs vs AI-generated images (224×224), so it works on ordinary high-resolution images a user
would actually upload — not only the 32×32 thumbnails of the original CIFAKE set.

| Property | Value |
|---|---|
| Architecture | EfficientNet-B0 (ImageNet-pretrained), fine-tuned |
| Task | Binary: Real photograph vs AI-generated |
| Input size | 224 × 224, ImageNet normalisation |
| Validation accuracy | **0.872 (87.2%)** |
| Held-out test | **95%** of real photos called Real; **90%** of AI images called AI |
| Runtime | CPU only, no GPU required |

**Honest limitation.** The training set is modest and art-leaning, so the model is strong but not
perfect. It can be wrong on image styles far from its training data (heavy filters, unusual artwork, or
AI generators it never saw). It is a research prototype, not a forensic tool.

---

## 1. The export — which artefacts leave the notebook

The export writes four things into an `artifacts/` folder:

| Artefact | What it is | Why the app needs it |
|---|---|---|
| `model_weights.pt` | Trained EfficientNet-B0 weights (best checkpoint) | The actual learned model |
| `config.json` | Input size (224), ImageNet mean/std, class mapping `{FAKE:0, REAL:1}`, threshold | Lets the app preprocess **exactly** as training, so results match |
| `labels.json` | The class labels | Human-readable output |
| `parity_samples/` + `parity_expected.json` | 3 images + their recorded `P(REAL)` | Evidence the app == training pipeline (see §4a) |

A **state_dict** is saved (not a pickled model): smaller, portable, and the standard PyTorch way. The
app rebuilds the architecture and loads the weights into it.

---

## 2. The design

The app is built in four stages. The user never touches the model directly — each stage has one job
and passes its result to the next:

![Design diagram: Browser → Flask app → Inference module → Model](docs/screenshots/design_diagram.png)

*Figure 4 — the four stages: Browser → Flask app → Inference module → Model.*

- **Browser** — shows the upload form and the result. No ML here.
- **Flask app (`app.py`)** — web layer only: receives the file, validates it (type, empty, corrupt),
  calls inference, renders. Saves nothing to disk.
- **Inference module (`inference.py`)** — loads the model **once** at startup, preprocesses using
  `config.json` (identical to training), returns a result dict (label, P(real), P(fake), confidence, timing).
- **Model (`artifacts/`)** — the exported EfficientNet-B0 weights + config on disk.

The same `inference.py` is reused by the web app, the parity check and the command-line tool.

---

## 3. The interface

The page uploads an image and returns an honest verdict showing the prediction, its confidence, and a
short honest statement. See Figures 1–3 in the Word document (`docs/screenshots/`).

The honest statement shown on every result:
*"This is a research prototype… using a fine-tuned EfficientNet-B0 model trained on real photographs and
AI-generated images at full resolution. It can be wrong — especially on image styles very different from
its training data. Do not treat its answer as proof."*

---

## 4. Testing evidence

### 4a. Parity check — the app matches the training pipeline

Run: `python parity_check.py`

| Sample | True label | Export P(real) | App P(real) | Difference |
|---|---|---|---|---|
| sample1_FAKE.jpg | FAKE | 0.001 | 0.001 | 0.000 |
| sample2_FAKE.jpg | FAKE | 0.576 | 0.595 | 0.019 |
| sample3_FAKE.jpg | FAKE | 0.026 | 0.026 | 0.000 |

**Result: PASS** — largest difference 0.019 (agreement to ~2 decimal places). The one larger gap is on a
borderline image whose probability sits near 0.5, where tiny JPEG-decoding differences matter most; the
other two match to 3 decimal places.

### 4b. Unseen inputs (not used in training)

On a balanced held-out test the app called **95%** of real photographs "Real" and **90%** of AI images
"AI". Three representative single uploads:

| # | Image (source) | Expected | Prediction | Confidence |
|---|---|---|---|---|
| 1 | Real high-resolution photo of a person | Real | Real photograph | 72.8% |
| 2 | Real photograph (held-out set) | Real | Real photograph | ✓ correct |
| 3 | AI-generated image (held-out set) | AI | AI-generated | ✓ correct |

Figure 2 shows input #1. You can reproduce this by dropping any image into the running app.

### 4c. Invalid input handled gracefully

The app rejects bad input with a message instead of crashing (no file, wrong type, empty, corrupt). See
Figure 3.

### 4d. Prediction time on a laptop CPU

One prediction ≈ **55 ms** (median of 9 runs; range 45–98 ms) on an Intel laptop CPU. The first
prediction after startup is slower (~125 ms) because the model warms up. Fast enough for interactive use
with no GPU.

---

## 5. How to run it (exact commands, as in the README)

```bash
cd milestone3
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000**.

Parity check: `python parity_check.py`
Single image: `python inference.py path\to\image.png`
