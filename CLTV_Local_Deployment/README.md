# Customer Lifetime Value (CLTV) — Local Streamlit App

This project turns the supplied `CLTV Predictions.ipynb` workflow into a local web application.

## What the notebook's dataset contains

The notebook used 89,392 records and these columns:

- `id` — customer identifier (excluded from model features)
- `gender`, `area`, `qualification`, `income`
- `marital_status`, `vintage`, `claim_amount`
- `num_policies`, `policy`, `type_of_policy`
- `cltv` — regression target

The notebook's reported best model was Hist Gradient Boosting:
- MAE: about 44,391.91
- RMSE: about 84,140.26
- R²: about 0.1153

These are the notebook's reported validation results, not a guarantee that a fresh run will reproduce them exactly. The R² is relatively low, so treat predictions as experimental estimates and improve validation/modeling before business use.

## 1. Project structure

```text
CLTV_Local_Deployment/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── run.bat
├── data/
│   └── train_BRCpofr.csv       # YOU MUST COPY YOUR CSV HERE
├── models/                     # generated after training
└── outputs/                    # generated reports
```

## 2. Install Python

Use Python 3.10–3.12. During Windows installation, enable **Add Python to PATH**.

Open PowerShell in this project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt or run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Add the dataset

Copy your original `train_BRCpofr.csv` into the `data` folder. The notebook itself does not contain the dataset file.

Expected path:

```text
CLTV_Local_Deployment/data/train_BRCpofr.csv
```

The CSV must contain `id` and `cltv`, plus the customer feature columns.

## 4. Train and save the model

```powershell
python train_model.py
```

This script:
1. Loads and cleans the training CSV.
2. Removes duplicate rows and duplicate IDs.
3. removes missing/non-positive target rows.
4. Splits the data into training and validation sets.
5. Fits preprocessing inside each model pipeline (median imputation, categorical imputation and one-hot encoding).
6. Compares Hist Gradient Boosting, Random Forest and Extra Trees using validation RMSE.
7. Retrains the best model on all cleaned labelled rows.
8. Saves `models/cltv_model.joblib`, metadata and validation reports.

## 5. Start the local website

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

Stop the server with `Ctrl + C`.

## 6. Use the app

- **Single customer:** enter the customer's feature values and click Predict CLTV.
- **Bulk CSV:** upload a CSV with the same feature columns (the `id` column is optional). Download the resulting CSV with `predicted_cltv`.

## Important corrections compared with the notebook

- The notebook's final “test” section reads the training CSV again. That is not a true unseen test set. This app does not label those rows as test predictions.
- The app accepts customer features without `cltv`; never provide the target column as an input feature.
- Preprocessing is fitted only on the training split during validation, avoiding validation leakage.
- The saved model includes preprocessing, so the app applies the same transformations at prediction time.

## Troubleshooting

- `Dataset not found`: place the CSV at `data/train_BRCpofr.csv`.
- `Model files are missing`: run `python train_model.py` successfully first.
- `Missing required feature columns`: ensure the uploaded CSV has every feature column listed in `models/metadata.json`.
- If a package installation fails, check `python --version`; use Python 3.10–3.12 and reinstall requirements in the active virtual environment.
