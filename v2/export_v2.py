"""Export version 2 crop models for the ESP32.

Two exports, both using the six keypad inputs (N, P, K, temperature,
humidity, pH) in that order:

1. v2/artifacts/crop_model_v2.tflite and crop_model_v2.h
   The scaled network. It is a drop-in replacement for the original model on
   the board: same six raw inputs, same 22 outputs in the same crop order. The
   scaling happens inside the model, so the firmware does not change.

2. v2/artifacts/crop_naive_bayes.h
   The Naive Bayes model written out as plain numbers: for each crop, the
   average and the variance of each input, plus the crop's prior. In the
   study it scored higher than the network (see v2/README.md), and on the board
   it needs no TensorFlow Lite at all, only a short loop. This script checks
   that the hand-written formula below gives the same answer as scikit-learn.

Run it from the repository folder:
    python v2/export_v2.py
"""

import math
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

# Reuse the exact data loading and network code from the study, so the exported
# model is the one that was measured.
from study_v2 import SIX_INPUTS, load_data, train_network

REPO_FOLDER = Path(__file__).resolve().parent.parent
ARTIFACTS = REPO_FOLDER / "v2" / "artifacts"
EXAMPLE = np.array([[90, 42, 43, 20.88, 82.0, 6.5]], dtype=np.float32)


def write_byte_header(model_bytes, path, name):
    """Same C header layout as the original notebook, with a new name."""
    with path.open("w", encoding="ascii") as header:
        header.write(f"#pragma once\nalignas(16) const unsigned char {name}[] = {{\n")
        for start in range(0, len(model_bytes), 16):
            group = model_bytes[start:start + 16]
            header.write("  " + ", ".join(f"0x{byte:02x}" for byte in group) + ",\n")
        header.write(f"}};\nconst unsigned int {name}_len = sizeof({name});\n")


def export_network(X_train, y_train, class_count):
    model = train_network(X_train, y_train, class_count)
    model.save(ARTIFACTS / "crop_model_v2.keras")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    model_bytes = converter.convert()
    (ARTIFACTS / "crop_model_v2.tflite").write_bytes(model_bytes)

    # Check that the Lite model gives the same scores as Keras before trusting it.
    keras_scores = model.predict(EXAMPLE, verbose=0)[0]
    lite = tf.lite.Interpreter(model_content=model_bytes)
    lite.allocate_tensors()
    lite.set_tensor(lite.get_input_details()[0]["index"], EXAMPLE)
    lite.invoke()
    lite_scores = lite.get_tensor(lite.get_output_details()[0]["index"])[0]
    np.testing.assert_allclose(lite_scores, keras_scores, atol=1e-5, rtol=1e-4)

    write_byte_header(model_bytes, ARTIFACTS / "crop_model_v2.h", "crop_model_v2")
    print(f"Network: {len(model_bytes):,} bytes, Lite scores match Keras.")


def c_float(value):
    """Write a number as a C float literal. C needs a decimal point: 79f is an error, 79.0f is fine."""
    text = f"{float(value):.6g}"
    if "." not in text and "e" not in text:
        text += ".0"
    return text + "f"


def naive_bayes_by_hand(reading, means, variances, priors):
    """The Naive Bayes formula written as plain loops.

    For each crop, add up:
      log(prior) + for each input: log of the bell-curve height at that reading.
    The crop with the largest total wins. This is exactly what the ESP32 loop
    in crop_naive_bayes.h needs to do.
    """
    totals = []
    for crop in range(len(priors)):
        total = math.log(priors[crop])
        for i in range(len(reading)):
            mean = means[crop][i]
            variance = variances[crop][i]
            total += -0.5 * math.log(2 * math.pi * variance) - (reading[i] - mean) ** 2 / (2 * variance)
        totals.append(total)
    return totals


def export_naive_bayes(X_train, y_train, X_test, names):
    model = GaussianNB().fit(X_train, y_train)
    means = model.theta_
    variances = model.var_  # Already includes scikit-learn's small smoothing term.
    priors = model.class_prior_

    # Prove the hand formula matches scikit-learn on every test row.
    for reading in X_test:
        by_hand = int(np.argmax(naive_bayes_by_hand(reading, means, variances, priors)))
        assert by_hand == int(model.predict(reading.reshape(1, -1))[0])

    lines = ["#pragma once", "// Gaussian Naive Bayes crop model, version 2.",
             "// Inputs, in order: N, P, K, temperature, humidity, pH.",
             f"const int CROP_COUNT = {len(names)};", "const int INPUT_COUNT = 6;",
             "const char* const CROP_NAMES[] = {" + ", ".join(f'"{n}"' for n in names) + "};"]
    for title, table in (("CROP_MEANS", means), ("CROP_VARIANCES", variances)):
        lines.append(f"const float {title}[{len(names)}][6] = {{")
        for row in table:
            lines.append("  {" + ", ".join(c_float(value) for value in row) + "},")
        lines.append("};")
    lines.append("const float CROP_LOG_PRIORS[] = {" + ", ".join(c_float(math.log(p)) for p in priors) + "};")
    # The same formula as naive_bayes_by_hand, in C, for the board.
    lines += [
        "",
        "#include <math.h>",
        "// Fills scores[] with one log-score per crop. Higher is better.",
        "inline void crop_scores(const float reading[6], float scores[CROP_COUNT]) {",
        "  for (int crop = 0; crop < CROP_COUNT; crop++) {",
        "    float total = CROP_LOG_PRIORS[crop];",
        "    for (int i = 0; i < INPUT_COUNT; i++) {",
        "      float variance = CROP_VARIANCES[crop][i];",
        "      float gap = reading[i] - CROP_MEANS[crop][i];",
        "      total += -0.5f * logf(6.2831853f * variance) - gap * gap / (2.0f * variance);",
        "    }",
        "    scores[crop] = total;",
        "  }",
        "}",
        "",
    ]
    (ARTIFACTS / "crop_naive_bayes.h").write_text("\n".join(lines), encoding="ascii")
    print(f"Naive Bayes: {len(names) * 6 * 2 + len(names)} numbers, hand formula matches scikit-learn on all {len(X_test)} test rows.")


def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    data, y, encoder = load_data()
    X = data[SIX_INPUTS].to_numpy(dtype=np.float32)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    (ARTIFACTS / "labels.txt").write_text("\n".join(encoder.classes_) + "\n", encoding="utf-8")
    export_network(X_train, y_train, len(encoder.classes_))
    export_naive_bayes(X_train, y_train, X_test, list(encoder.classes_))
    print(f"Saved to {ARTIFACTS}")


if __name__ == "__main__":
    main()
