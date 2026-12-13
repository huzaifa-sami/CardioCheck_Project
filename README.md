---
title: CardioCheck Heart Disease Risk
emoji: ❤️
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.68.0"
app_file: app.py
pinned: false
license: mit
---

# CardioCheck

CardioCheck is an educational heart-disease risk screening app built with a
Random Forest machine learning model and Streamlit.

> **Important:** This application is not a medical device and does not provide
> a diagnosis. It must not replace advice from a qualified healthcare
> professional.

## Hugging Face Deployment

This repository is configured for a Hugging Face **Streamlit Space**.

1. Create a new Hugging Face Space.
2. Select **Streamlit** as the SDK.
3. Upload the repository files, including `app.py`, `requirements.txt`,
   `models/`, and `data/`.
4. Wait for the build to finish and open the app.

The deployment entry point is `app.py`. Hugging Face reads the dependency list
from `requirements.txt`.

## Features

- Patient health information form
- Random Forest heart-disease risk prediction
- Estimated probability for the positive disease class
- Clear educational and medical-disclaimer messaging
- Saved imputation and scaling preprocessing objects

## Input Features

The model uses the following 13 features:

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | 0 = female, 1 = male |
| `cp` | Chest pain type, 1-4 |
| `trestbps` | Resting blood pressure in mm Hg |
| `chol` | Serum cholesterol in mg/dl |
| `fbs` | Fasting blood sugar above 120 mg/dl: 0 = no, 1 = yes |
| `restecg` | Resting ECG result: 0-2 |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina: 0 = no, 1 = yes |
| `oldpeak` | ST depression induced by exercise |
| `slope` | Slope of the peak exercise ST segment: 1-3 |
| `ca` | Number of major vessels: 0-3 |
| `thal` | Thalassemia category: 3, 6, or 7 |

## Local Development

Create an isolated Python environment and install the dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

If the saved model files are missing or have been changed, regenerate them
from the project dataset:

```bash
python main.py
```

This writes the model and preprocessing files to `models/`.

## Project Structure

```text
CardioCheck_Project/
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── data/
│   └── processed.cleveland.data
└── models/
    ├── random_forest_model.pkl
    ├── imputer.pkl
    └── scaler.pkl
```

## Model Information

The project trains candidate classifiers on the Cleveland heart-disease dataset
and saves the Random Forest model. The app applies the saved median imputer and
standard scaler before inference.

The probability shown by the app is a model estimate for the positive class.
It is not a calibrated or clinically validated probability of an individual's
actual disease risk.

## Dataset

The project uses the Cleveland processed heart-disease data. Missing values
are represented by `?` in the source file and handled by median imputation
during preprocessing.
