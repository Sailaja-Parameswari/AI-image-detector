"""Inference module: loads the exported EfficientNet-B0 and classifies one image.

This is deliberately separate from the Flask layer (app.py) so the exact same code
can be used by the web app, by the parity check, and by any batch script. It loads
the model ONCE at import time, then `predict()` is called per image.

The preprocessing here mirrors the notebook's `eval_tf` EXACTLY (same resize, crop,
and ImageNet normalisation, read from config.json) - that is what makes the
notebook/app parity check agree to 2-3 decimal places.
"""
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0
from PIL import Image

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
_DEVICE = torch.device("cpu")  # the app targets a laptop CPU


def _load_config():
    cfg_path = ARTIFACTS / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing {cfg_path}. Run the notebook's export cell (section 10) and copy the "
            f"'artifacts/' folder into {ARTIFACTS.parent.name}/artifacts/."
        )
    with open(cfg_path) as f:
        return json.load(f)


_CFG = _load_config()

# Rebuild the architecture and load the trained weights
_model = efficientnet_b0(weights=None)
_model.classifier[1] = nn.Linear(_model.classifier[1].in_features, _CFG["num_classes"])
_state = torch.load(ARTIFACTS / "model_weights.pt", map_location=_DEVICE)
_model.load_state_dict(_state)
_model.eval()

# Preprocessing identical to the notebook's eval_tf
_tf = transforms.Compose([
    transforms.Resize(_CFG["img_size"]),
    transforms.CenterCrop(_CFG["img_size"]),
    transforms.ToTensor(),
    transforms.Normalize(_CFG["normalize_mean"], _CFG["normalize_std"]),
])


def predict(pil_image):
    """Classify one PIL image. Returns a dict with label, probabilities, confidence, timing."""
    img = pil_image.convert("RGB")
    x = _tf(img).unsqueeze(0).to(_DEVICE)

    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(_model(x), dim=1)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    p_real = float(probs[_CFG["prob_index_real"]].item())
    p_fake = 1.0 - p_real
    is_real = p_real >= _CFG["decision_threshold"]
    label = "Real photograph" if is_real else "AI-generated"
    confidence = max(p_real, p_fake)

    return {
        "label": label,
        "is_real": is_real,
        "p_real": p_real,
        "p_fake": p_fake,
        "confidence": confidence,
        "inference_ms": elapsed_ms,
    }


if __name__ == "__main__":
    # Quick manual check: python inference.py some_image.png
    import sys
    if len(sys.argv) > 1:
        r = predict(Image.open(sys.argv[1]))
        print(f"{sys.argv[1]} -> {r['label']} "
              f"(P(real)={r['p_real']:.3f}, confidence={r['confidence']*100:.1f}%, "
              f"{r['inference_ms']:.0f} ms)")
    else:
        print("Model loaded OK. Usage: python inference.py <image_path>")
