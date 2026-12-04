# Crop Recommendation for an ESP32

I built a crop recommender that takes six readings: nitrogen, phosphorus, potassium, temperature, relative humidity, and soil pH. It ranks 22 crops and returns the top four. On the ESP32 prototype, I entered readings with a keypad and read the recommendations on a display. This repository covers the Python side, from training the network to turning its weights into a C header for the board.

## Try the notebook

1. Download or clone the repository, then open a terminal in its folder.
2. In a Python 3.10 environment, run `python -m pip install -r requirements.txt`, then `python -m notebook`.
3. Open [crop_recommendation.ipynb](crop_recommendation.ipynb) and run the cells in order. To try your own readings, edit the six numbers in **Try one reading**. Keep them in the same order as the example.

The [project CSV](data/Project_data.csv) contains 2,200 rows, with 100 for each crop. The source is [Atharva Ingle's Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset). See [data provenance and license](data/README.md). Rainfall is present in the table but wasn't an input to this model.

## What the model got right and wrong

In my original notebook run, the first-ranked crop matched the dataset label for **405 of 440 test rows (92.05%)**. For the example reading below, the network ranked rice first, followed by jute, watermelon, and banana.

| N | P | K | Temperature (°C) | Relative humidity (%) | pH |
|---:|---:|---:|---:|---:|---:|
| 90 | 42 | 43 | 20.88 | 82.0 | 6.5 |

The overall score hides a useful difference: the model recognized all 19 rice examples, but only 10 of 23 pigeonpea examples and 13 of 23 jute examples. The [full classification report](results/original_report.txt) is from that same run. This test measures agreement with labels in the dataset. It doesn't tell us which crop would give the best yield on a particular farm.

## From training to the board

The notebook keeps the original 80/20 split (random state 42). Of the 1,760 rows left after the test split, 352 are used for validation. The network has three hidden layers with 128, 64, and 32 units, batch normalization and dropout, and trains for 100 epochs. The original run didn't fix the initial model weights; a retrained model can give different scores.

The last cells write a Keras model, a float32 TensorFlow Lite model, a C header containing the model bytes, and the crop names in output order to `artifacts/`. Before writing the header, the notebook compares the Lite scores with the Keras scores for the example reading. Keep the labels with the model that generated them: output index 0 means the first crop in that list. The generated header is an input to an embedded project; the keypad, display and ESP32 firmware are not included here.

## Version 2

[v2/](v2/) adds a more careful evaluation next to this original work, which stays unchanged. It compares five models using five folds of training data, then evaluates them on the original 440 test rows. With the same six inputs, a random forest matched the dataset label on 430 of 440 rows (97.7%), compared with 405 (92.05%) for the original network. It also measures how much a rainfall reading would add, and exports a Naive Bayes model for the ESP32 as a small C header. Version 2 was written with help from an AI assistant. See the [version 2 README](v2/README.md) for the results, the reason for each change, and its limits.
