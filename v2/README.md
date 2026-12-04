# Crop recommendation, version 2

Version 2 sits beside the original notebook, which is unchanged. It asks three questions the original run could not answer:

1. Is the neural network the right model for six sensor readings, or does a simpler model do better?
2. Is the 92% score stable, or did that run get lucky with its split and starting weights?
3. How much accuracy does the ESP32 lose by not having a rainfall reading?

Version 2 was written with help from an AI assistant (Claude). I reviewed and ran it, and the numbers below come from that run.

## Results

Every model was tested on **the same 440 test rows as the original notebook** (same 80/20 split, `random_state=42`). The model for each input set was chosen by 5-fold cross-validation on the 1,760 training rows only. The test rows were used once, at the end.

**Six ESP32 inputs** (N, P, K, temperature, humidity, pH):

| Model | Cross-validation accuracy (mean ± std) | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Original network (original notebook run) | not measured | 92.05% | 0.92 |
| Scaled network (v2) | 95.1% ± 0.7 | 93.2% | 0.929 |
| **Random forest (chosen)** | **96.8% ± 0.6** | **97.7%** | **0.976** |
| Naive Bayes | 96.4% ± 0.8 | 95.9% | 0.957 |
| k-nearest neighbours | 93.2% ± 1.5 | 90.0% | 0.893 |
| Logistic regression | 90.7% ± 0.7 | 90.9% | 0.907 |

**With rainfall added** (seven inputs): Naive Bayes was chosen (99.6% cross-validation, **99.5% test**), with random forest close behind (99.4% / 99.3%).

What the numbers say:

- **The choice of model mattered most.** Random forest got 430 of 440 test rows right, compared with 405 for the original network. The weak crops from the original report improved: jute F1 went from 0.72 to 0.92, pigeonpeas from 0.57 to 0.91, and lentil from 0.71 to 0.85. The full report is in [results/report_six_inputs.txt](results/report_six_inputs.txt).
- **Scaling the inputs helped the network only a little.** As a check, I retrained the original unscaled network with three different seeds. It scored 91.6%, 91.6% and 89.1%. The scaled network scored 93.2%. The batch normalization layers in the original model were probably already doing some of the scaling.
- **Rainfall is worth about 2 to 3 points.** Without it, the random forest's 10 mistakes were rice and jute mixed up (4), and pigeonpeas, mothbeans, blackgram and lentil mixed up (6). With rainfall, only 2 mistakes remain, both rice labelled as jute. A rain gauge or a rainfall value typed in on the keypad would be the most useful hardware upgrade.
- **Top-4 accuracy is 100% for almost every model.** The true crop was in the board's top four for every test row. So the top-4 display was already reliable. The difference between models is about which crop is ranked first.

### Limits

These scores measure agreement with the dataset's labels. They do not say which crop would give the best yield on a real farm. The dataset has exactly 100 rows per crop and very clean, separate clusters, so real sensor readings from a field would almost certainly score lower. I ran this with TensorFlow 2.22 and scikit-learn 1.9 on Python 3.13. With the pinned TensorFlow 2.15, the network scores may differ slightly. The scikit-learn models should not change.

## What changed, and why

| Change | Why it helps |
|---|---|
| Fixed random seed (`SEED = 42`) | The original run did not fix the starting weights, so every retrain gave a different score. Now the same command gives the same numbers. |
| Inputs scaled (a `Normalization` layer inside the network, `StandardScaler` for k-NN and logistic regression) | Potassium goes up to 205 while pH stays near 6.5. Without scaling, large-number inputs dominate distance-based models. The scaling is learned from training rows only, so no test information leaks in. |
| Early stopping (patience 20) | Training stops when validation loss stops improving, and the best epoch's weights are kept instead of epoch 100's. |
| 5-fold cross-validation on the training rows | One split can be lucky. Five folds give an average and a spread, and the model is chosen without looking at the test rows. |
| Five model types compared | Shows whether a network is needed at all. For six clean numbers, a random forest was more accurate. |
| Top-4 accuracy reported | The board shows four crops, so this is the score the user actually sees. |
| Rainfall run | Measures the cost of the missing sensor instead of guessing. |

## Using it on the ESP32

`export_v2.py` writes two options to `v2/artifacts/` (ignored by git, like the original `artifacts/` folder):

- **`crop_model_v2.tflite` / `crop_model_v2.h`**: the scaled network. It is a drop-in replacement: it takes the same six raw readings and returns the same 22 scores in the same order (`labels.txt`). The firmware does not change, because the scaling is inside the model. The script checks that the Lite scores match Keras before writing the header.
- **`crop_naive_bayes.h`**: the Naive Bayes model as 286 plain numbers (an average and a variance for each crop and input, plus each crop's prior), along with a 10-line C function, `crop_scores()`. It scored 2.7 points higher than the network on the test rows and needs no TensorFlow Lite on the board. The script checks that the hand-written formula picks the same crop as scikit-learn on all 440 test rows.

The random forest scored highest but is not exported. 300 trees would be large on an ESP32 and harder to explain line by line. Naive Bayes is 1.8 points behind it and much simpler.

## Run it

From the repository folder, using the same environment as the notebook:

```console
python v2/study_v2.py    # about 5 minutes on a laptop CPU; writes v2/results/
python v2/export_v2.py   # writes v2/artifacts/
```

Files in [results/](results/): `model_comparison.csv` (every model, both input sets), `report_*.txt` (per-crop scores for the chosen model), and `confusion_*.png`.
