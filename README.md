# Temporal Deep Learning for Crop Yield Prediction

A B.Tech Computer Science project exploring crop-yield prediction from historical agricultural statistics and environmental observations. It compares a temporal Long Short-Term Memory (LSTM) model with a Ridge Regression baseline, using chronological evaluation to reduce temporal leakage.

> **Research note:** This is an academic experiment, not a production forecasting service. Annual national-level data provides a limited number of temporal samples, so model metrics should be interpreted cautiously.

## Project Goals

- Combine crop-yield records with environmental variables.
- Prepare cleaned, chronological feature sequences.
- Evaluate an LSTM against a simpler Ridge Regression baseline.
- Save model outputs, predictions, and evaluation figures for review.

## Data Sources

- **FAOSTAT:** historical crop production and yield statistics.
- **NASA POWER:** environmental variables including air temperature (T2M), corrected precipitation (PRECTOTCORR), relative humidity (RH2M), and solar radiation (ALLSKY_SFC_SW_DWN).
- **MODIS NDVI / Google Earth Engine:** optional extension described as future work, not a required input to the current workflow.

Always record the exact download date, filters, units, and source metadata when reproducing an experiment.

## Workflow

1. Retrieve agricultural and environmental data.
2. Clean missing or invalid observations.
3. Encode crop categories and scale numerical features.
4. Construct consecutive five-year sequences.
5. Split training and test data chronologically.
6. Train an LSTM with regularization and early stopping.
7. Train a Ridge Regression baseline.
8. Inverse-transform predictions and evaluate MAE, RMSE, and R².
9. Save models, predictions, and figures.

## Architecture

```text
FAOSTAT yield data + NASA POWER variables
                  |
                  v
             Data cleaning
                  |
                  v
          Feature engineering
                  |
                  v
        Five-year time sequences
                  |
           +------+------+
           |             |
           v             v
          LSTM      Ridge baseline
           |             |
           +------+------+
                  |
                  v
       Metrics, predictions, figures
```

## Screenshots and Results

Add genuine experiment outputs to `docs/screenshots/` or `results/figures/` and link them here once generated. Useful captures include:

- Actual-vs-predicted yield plot
- Model comparison (MAE / RMSE / R²)
- Training and validation loss
- A sample of the cleaned feature table

Do not add placeholder metrics. Report the dataset period, test split, units, and baseline alongside any results.

## Repository Structure

```text
.
├── Temporal_Crop_Yield_Prediction_Real_Data.ipynb
├── requirements.txt
├── nasa_power_environment.py
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   └── evaluate_model.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── results/
│   ├── predictions/
│   └── figures/
└── docs/
    └── project_report.md
```

## Run in Google Colab

**Notebook:** [Open the project notebook in Google Colab](https://colab.research.google.com/github/Naveen022004/Temporal-Deep-Learning-Crop-Yield-Prediction/blob/main/Temporal_Crop_Yield_Prediction_Real_Data.ipynb)

1. Open the notebook using the link above.
2. In Colab, choose **Runtime → Run all**.
3. Follow any prompts for data retrieval or file access.
4. Review generated predictions, metrics, and figures in the notebook output.

## Run Locally

**Requirements:** Python 3.10+ and pip. TensorFlow compatibility depends on your Python and operating-system versions.

```bash
git clone https://github.com/Naveen022004/Temporal-Deep-Learning-Crop-Yield-Prediction.git
cd Temporal-Deep-Learning-Crop-Yield-Prediction

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Then open `Temporal_Crop_Yield_Prediction_Real_Data.ipynb` in Jupyter or VS Code and run the notebook cells in order. If TensorFlow cannot be installed for your Python version, use the Colab notebook with a compatible runtime.

## Evaluation Metrics

- **MAE:** mean absolute prediction error, in the target's units.
- **RMSE:** gives greater weight to larger errors.
- **R²:** compares model performance with predicting the target mean; a negative value indicates worse performance than that baseline on the evaluated split.

## Current Demo

The reproducible demonstration is the linked Colab notebook. A hosted interactive web demo is not currently documented.

## Future Improvements

- Add district-level and seasonal observations where available.
- Include soil, irrigation, and crop-management features.
- Evaluate GRU, Random Forest, and gradient-boosting baselines.
- Expand validation across regions and time periods.
- Track experiments and data versions for reproducibility.

## Author

**Naveen Sindhu** · [GitHub](https://github.com/Naveen022004)
