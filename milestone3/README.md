# AI-Generated Image Detector — Web App (Milestone 3)

A small Flask web app that loads the trained **EfficientNet-B0** model from Milestone 2 and
classifies an uploaded image as a **real photograph** or **AI-generated**, with a confidence score.

**Student:** M. Sailaja Parameswari (A00099925) · University of Roehampton

---

## 1. Get the model artefacts

The trained model is produced in the Milestone 2 notebook. Run the notebook's
**section 10 — "Export for the web app"** cell, then download the `artifacts/` folder from Colab
and copy its contents into [`milestone3/artifacts/`](artifacts/) so you have:

```
milestone3/artifacts/model_weights.pt
milestone3/artifacts/config.json
milestone3/artifacts/labels.json
milestone3/artifacts/parity_expected.json
milestone3/artifacts/parity_samples/sample1_*.png (x3)
```

## 2. Install and run

```bash
cd milestone3
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py
```

Then open **http://127.0.0.1:5000** in your browser, choose an image, and click **Analyse image**.

To stop the server, press `Ctrl+C` in the terminal.

## 3. Check the app matches the notebook (parity)

```bash
python parity_check.py
```

This runs the 3 exported sample images through the app and compares the probabilities against the
ones recorded in the notebook. They should agree to 2–3 decimal places.

## 4. Classify a single image from the command line (optional)

```bash
python inference.py path\to\image.png
```

---

## Project layout

```
milestone3/
├─ app.py              # Flask routes (web layer)
├─ inference.py        # loads the model, preprocesses, predicts
├─ parity_check.py     # notebook-vs-app probability check
├─ requirements.txt
├─ templates/index.html
├─ static/style.css
└─ artifacts/          # exported model files go here
```

## Notes & limitations

- Runs on **CPU** — no GPU needed.
- The model is a fine-tuned **EfficientNet-B0** trained on real photographs vs AI-generated images
  at full resolution (224×224). It can still be wrong on image styles far from its training data
  (heavy filters, unusual artwork, or AI tools it never saw).
- This is a research prototype, not a forensic tool. Do not treat its answer as proof.
