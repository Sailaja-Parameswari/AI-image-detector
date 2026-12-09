"""Parity check: do the notebook and the app agree on the same images?

Loads the 3 parity samples exported by the notebook (artifacts/parity_samples/) and
their recorded notebook probabilities (artifacts/parity_expected.json), runs them
through the app's own inference module, and prints both side by side with the
difference. Agreement to 2-3 decimal places is the evidence Milestone 3 asks for.

Run:  python parity_check.py
"""
import json
from pathlib import Path

from PIL import Image

import inference

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"


def main():
    expected_path = ARTIFACTS / "parity_expected.json"
    if not expected_path.exists():
        raise SystemExit(
            "Missing artifacts/parity_expected.json. Run the notebook export cell (section 10) "
            "and copy the artifacts/ folder here."
        )
    expected = json.load(open(expected_path))

    print(f"{'sample':24} {'true':6} {'notebook P(real)':>16} {'app P(real)':>13} {'diff':>8}")
    print("-" * 72)
    max_diff = 0.0
    for name, info in expected.items():
        img = Image.open(ARTIFACTS / "parity_samples" / name)
        result = inference.predict(img)
        nb, ap = info["p_real"], result["p_real"]
        diff = abs(nb - ap)
        max_diff = max(max_diff, diff)
        print(f"{name:24} {info['true_label']:6} {nb:16.3f} {ap:13.3f} {diff:8.4f}")

    print("-" * 72)
    verdict = "PASS" if max_diff < 0.005 else "CHECK"
    print(f"Largest difference: {max_diff:.4f}  ->  {verdict} "
          f"(agree to {'3' if max_diff < 0.0005 else '2'} decimal places)")


if __name__ == "__main__":
    main()
