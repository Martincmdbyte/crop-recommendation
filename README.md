# Crop Recommendation for an ESP32

I built this crop recommender for my undergraduate thesis at the University of Cape Coast in 2024. It takes six readings (nitrogen, phosphorus, potassium, temperature, relative humidity, and soil pH), ranks 22 crops, and returns the top four. On the ESP32 prototype, I typed the readings on a 4x4 keypad and read the four recommendations on a 20x4 LCD. I demonstrated the device at the Ghana satellite meeting of the Third African Conference on Precision Agriculture in December 2024.

This repository holds the Python side of the project: the notebook I ran for my thesis, unedited, and the dataset it used. The keypad, display, and ESP32 firmware are not included.

## Run the notebook

I ran the notebook in Google Colab, so it reads the data from `/content/Project_data.csv`.

1. Open [thesis_2024_original.ipynb](Project_.ipynb) in Google Colab.
2. Upload [data/Project_data.csv](data/Project_data.csv) to the session through the Files panel.
3. Run the first cell to train and evaluate the model, then the cell that saves it as `crop_recommendation_model.h5`. The cells near the end convert the saved model and write the C header.

To run it on your own computer instead, change `file_path` in the first cell to `data/Project_data.csv` and install pandas, scikit-learn, TensorFlow, matplotlib, and seaborn. The two header cells use the `xxd` command, which comes with Linux and macOS but not with Windows.

The project CSV contains 2,200 rows, with 100 for each crop. The source is [Atharva Ingle's Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset). See [data provenance and license](data/README.md). Rainfall is in the table, but it wasn't an input to this model.

## What the model got right and wrong

In the run saved in the notebook, the first-ranked crop matched the dataset label for **405 of 440 test rows (92.05%)**. For the example reading below, the network ranked rice first, followed by jute, watermelon, and banana.

| N | P | K | Temperature (°C) | Relative humidity (%) | pH |
|---:|---:|---:|---:|---:|---:|
| 90 | 42 | 43 | 20.88 | 82.0 | 6.5 |

The overall score hides a useful difference. The model recognized all 19 rice examples, but only 10 of 23 pigeonpea examples and 13 of 23 jute examples. The full classification report is printed under the first cell. This test measures agreement with the labels in the dataset. It doesn't tell us which crop would give the best yield on a particular farm.

## From training to the board

The data is split 80/20 into training and test sets (random state 42). Of the 1,760 training rows, 20% (352) are held out for validation. The network has three hidden layers with 128, 64, and 32 units, each followed by batch normalization and dropout, and it trains for 100 epochs on the raw readings, without scaling. The initial weights weren't fixed, so retraining can give slightly different scores.

After training, the notebook saves the model, converts it with `TFLiteConverter.from_keras_model`, and uses `xxd` to write the TensorFlow Lite file as a C array named `model`, which the ESP32 sketch loaded with the EloquentTinyML library. The crop names follow the alphabetical order of `label_encoder.classes_`, so output index 0 is apple.
