# Temporal Deep Learning for Crop Yield Prediction

An academic machine-learning project that explores **annual crop-yield prediction for India** by combining historical FAOSTAT yield records with environmental variables retrieved from NASA POWER. The main notebook trains an LSTM sequence model and compares it with a Ridge Regression baseline using a chronological train/test split.

> **Project status:** Research/learning prototype. The repository contains the research notebook, reusable Python helpers, and a Streamlit dashboard that retrieves public data and runs an experimental historical model comparison. It does not contain committed raw datasets, trained model files, prediction outputs, or precomputed evaluation results. Treat outputs as experimental, not as operational agricultural forecasts.

## Problem Statement

Crop yield is influenced by environmental conditions that vary over time. This project investigates whether a short history of annual environmental observations, together with crop identity, can help estimate the following year's yield.

The current notebook focuses on three crops in India:

- Wheat
- Rice
- Maize

The target is yield expressed in **tonnes per hectare**. This is a national-level exploratory experiment, not a district-level or farm-level forecasting system.

## Data Sources and Provenance

The notebook retrieves data at runtime rather than reading a committed dataset.

| Source | Data used | How it is used |
| --- | --- | --- |
| [FAOSTAT – Crops and livestock products](https://www.fao.org/faostat/en/#data/QCL) | India crop-yield records for Wheat, Rice, and Maize | Filters the normalized production CSV to India and yield elements; converts values labelled hg/ha to tonnes/ha |
| [NASA POWER](https://power.larc.nasa.gov/) | Daily point data for T2M, PRECTOTCORR, RH2M, and ALLSKY_SFC_SW_DWN | Requests data from the NASA POWER daily point API at latitude 22.9734, longitude 78.6569, then aggregates each point by year and averages five regional point samples equally |

**Important provenance details**

- The notebook downloads the FAOSTAT normalized production archive from the FAO bulk-download endpoint: `https://bulks-faostat.fao.org/production/Production_Crops_Livestock_E_All_Data_(Normalized).zip`.
- NASA POWER requests use the `AG` community and the daily point endpoint: `https://power.larc.nasa.gov/api/temporal/daily/point`.
- Annual NASA POWER features are calculated as the mean of daily T2M, mean of daily RH2M, sum of daily PRECTOTCORR, and mean of daily ALLSKY_SFC_SW_DWN.
- The dashboard now samples five representative regional coordinates (Punjab, Uttar Pradesh, Maharashtra, Telangana, and Karnataka), aggregates each point to annual values, and takes an unweighted mean across available points. This is an exploratory multi-region weather proxy: it is **not** area-weighted, crop-specific, or a validated national climate estimate. The original notebook still documents its own fixed-coordinate experiment and must not be confused with the dashboard's multi-region pipeline.
- Exact download timestamps, source file version, query response archive, and a fixed study-period statement are not recorded in the repository. The year range is derived at runtime from the available FAOSTAT records.
- The repository's `data/raw/` and `data/processed/` directories contain only `.gitkeep` placeholders. No raw data files are committed.

For reproducible research, retain the downloaded source files and record retrieval dates, units, filters, coordinates, and API parameters with each experiment.

## Methodology

The main workflow is implemented in `Temporal_Crop_Yield_Prediction_Real_Data.ipynb`.

1. Download and extract the FAOSTAT normalized production archive.
2. Filter India records for Wheat, Rice, and Maize and retain yield observations.
3. Normalize supported FAOSTAT units (`hg/ha`, `kg/ha`, and tonne-based units) to tonnes/ha; retain the original source unit.
4. Request daily NASA POWER environmental variables for each year represented in the crop-yield data.
5. Aggregate daily environmental observations to annual features and merge them with crop-yield records by year.
6. Build chronological sequences separately for each crop. The notebook uses a **three-year input window** and predicts the yield for the following year. Sequences with non-consecutive years are skipped.
7. One-hot encode crop identity and append it to each timestep's environmental features.
8. Split samples chronologically, fit feature and target standardization on the training data, and transform the test data using those training-fitted scalers.
9. Train an LSTM and a Ridge Regression baseline, evaluate both, and save a prediction CSV and an actual-versus-predicted plot.

The reusable helper in `src/feature_engineering.py` defaults to a five-year sequence length, but the current main notebook explicitly sets `WINDOW=3`. The notebook is the source of truth for the active experiment configuration.

## Model Architecture

### LSTM sequence model

The notebook constructs a Keras Sequential model with:

- Input shape: sequence length × feature count (three timesteps in the notebook; four environmental features plus crop one-hot features).
- LSTM layer with 16 units, 0.10 dropout, and L2 kernel regularization (`1e-4`).
- Dense layer with 8 units and ReLU activation, also using L2 regularization (`1e-4`).
- Dropout layer with rate 0.10.
- Dense output layer with one value for the yield estimate.

Training uses the Adam optimizer (learning rate `3e-4`, clip norm 1.0), Huber loss, early stopping, and learning-rate reduction on plateau. The notebook configures up to 300 epochs and disables training-data shuffling.

### Baseline

A Ridge Regression model (`alpha=10.0`) is trained on flattened temporal feature sequences. It provides a simpler comparison point for the LSTM.

The notebook selects the model with the lower test MAE for the final actual-versus-predicted plot. This model-selection step does not, by itself, establish that either model generalizes well.

## Evaluation

The notebook calculates the following metrics for both models on the chronological test split:

- **MAE** — mean absolute error, in tonnes per hectare.
- **RMSE** — root mean squared error, in tonnes per hectare.
- **R²** — coefficient of determination; a negative value means the model performed worse than predicting the test-set mean.

**Numerical results are not documented yet.** The committed notebook has no saved execution outputs, and `results/predictions/` and `results/figures/` contain only placeholders. Run the notebook to generate metrics and artifacts before adding performance claims here. When reporting results, include the test years, sample count, target units, and both LSTM and Ridge scores.

## Technology Stack

- Python
- NumPy and pandas for data processing
- Requests for FAOSTAT and NASA POWER data retrieval
- scikit-learn for scaling, Ridge Regression, and evaluation metrics
- TensorFlow / Keras for the LSTM
- Matplotlib for plotting
- Jupyter Notebook / Google Colab for the original research workflow
- Streamlit and Plotly for the interactive dashboard

Dependency ranges are listed in [requirements.txt](requirements.txt).

## Repository Structure

```text
Temporal-Deep-Learning-Crop-Yield-Prediction/
├── Temporal_Crop_Yield_Prediction_Real_Data.ipynb  # Main end-to-end notebook
├── requirements.txt
├── app.py                                           # Streamlit dashboard
├── app_utils.py                                     # Dashboard data + sequence utilities
├── runtime.txt                                      # Python 3.11 runtime for Streamlit Cloud
├── nasa_power_environment.py                       # Standalone NASA POWER downloader
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                             # Cleaning and scaling helpers
│   ├── feature_engineering.py                       # Consecutive-year sequence helper
│   ├── nasa_power_environment.py                    # NASA POWER retrieval helpers
│   ├── train_model.py                               # LSTM and Ridge training helpers
│   └── evaluate_model.py                            # Metrics and prediction export helpers
├── data/
│   ├── raw/                                         # Downloaded data (not committed)
│   └── processed/                                   # Processed data (not committed)
├── models/                                          # Saved models (not committed)
├── results/
│   ├── predictions/                                 # Generated prediction files
│   └── figures/                                     # Generated plots
└── docs/
    └── project_report.md                            # Project report outline
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Naveen022004/Temporal-Deep-Learning-Crop-Yield-Prediction.git
cd Temporal-Deep-Learning-Crop-Yield-Prediction
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Use a Python version compatible with the TensorFlow release available for your operating system.

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the main experiment

Start Jupyter:

```bash
jupyter notebook
```

Open `Temporal_Crop_Yield_Prediction_Real_Data.ipynb` and run the cells in order. The notebook downloads the required FAOSTAT and NASA POWER data during execution, so an internet connection is required. Review the generated metric output and files under `results/`.

### Optional: download NASA POWER data separately

The standalone downloader uses its own default year range (2000–2024) and the same fixed coordinate pair. Run:

```bash
python nasa_power_environment.py
```

It writes `nasa_power_environmental_data.csv` in the repository root. This standalone output is not automatically substituted into the notebook's end-to-end workflow.


## Run the Streamlit Dashboard

The repository now includes an interactive dashboard in `app.py`. It keeps the original notebook intact and provides:

- **Yield explorer:** annual FAOSTAT yield trends for Wheat, Rice, and Maize.
- **Climate explorer:** annual NASA POWER temperature, precipitation, humidity, and solar-radiation trends.
- **Model evaluation:** train an LSTM and Ridge baseline on consecutive-year sequences, then compare them on a chronological historical test split. The score table includes MAE, RMSE, MAPE, mean prediction bias (prediction minus actual), and R², with a separate crop-level breakdown.
- **Data export:** download the matched annual dataset and held-out test predictions as CSV files. Prediction exports include a stable sample ID, crop, target year, national yield geography, yield unit, and the NASA POWER sample regions and the equal-weight aggregation method used by the dashboard.

### Run locally

Use Python 3.11 (the Streamlit deployment runtime is pinned in `runtime.txt`):

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

macOS / Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

On first use, choose a NASA POWER year range and select **Load / refresh real data** in the sidebar. Data retrieval can take several minutes because NASA POWER daily observations are requested year by year. Successful downloads are cached by Streamlit. Select **Train and evaluate models** in the Model evaluation tab to run training; the app does not retrain automatically on every page rerun.

### Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Create a new app and select this repository and the `main` branch after the dashboard changes are merged.
3. Set the app entry point to `app.py`.
4. Keep `requirements.txt` and `runtime.txt` in the repository root.

A public deployment URL is not available until the app is deployed from the Streamlit Community Cloud account.

### Important interpretation note

The dashboard compares models on held-out historical years only. It does **not** generate a validated future-year forecast: no future environmental inputs are synthesized, and the national crop-yield series is paired with a five-point NASA POWER weather sample that is not area-weighted or crop-specific. Results are experimental and must not be used as operational agricultural advice. The LSTM training step may also be resource-intensive on small free hosting instances.

## Run in Google Colab

[Open the main notebook in Google Colab](https://colab.research.google.com/github/Naveen022004/Temporal-Deep-Learning-Crop-Yield-Prediction/blob/main/Temporal_Crop_Yield_Prediction_Real_Data.ipynb)

Because the notebook's dependency-install cell expects `requirements.txt` to be present in the working directory, first add and run this setup cell **before** the existing `pip install -r requirements.txt` cell:

```python
!git clone https://github.com/Naveen022004/Temporal-Deep-Learning-Crop-Yield-Prediction.git
%cd Temporal-Deep-Learning-Crop-Yield-Prediction
```

Then run the existing dependency-install cell and execute the remaining notebook cells from top to bottom. The workflow needs internet access to retrieve FAOSTAT and NASA POWER data. Colab runtime storage is temporary; download or save any outputs you want to keep.

## Limitations and Current Status

- The dataset is national-level and combines crop yields with environmental data from a single selected NASA POWER coordinate, which may not represent conditions across India. Exported yield geography is therefore labelled `India (national)` and the weather sample regions and spatial aggregation method are reported separately; the weather point must not be interpreted as the location of the yield observation.
- The number of annual samples is limited; the notebook stops if too few temporal samples are available.
- The model is an exploratory baseline and has not been documented as externally validated or suitable for operational decisions.
- Raw data, exact retrieval metadata, notebook execution outputs, and numerical model results are not committed.
- The Streamlit dashboard is included in the repository, but a hosted deployment URL is not yet configured.

## Future Improvements

- Preserve raw downloads and record data versions, retrieval dates, units, and API parameters.
- Replace the exploratory five-point weather proxy with state/district-level crop yields and crop-area-weighted weather aggregates when compatible public data are available.
- Add robust validation across years and regions, and compare against additional baselines.
- Commit reproducible experiment summaries and genuine plots after validating the pipeline.
- Deploy and monitor the Streamlit dashboard, then record its public URL once deployment succeeds.

## Author

**Naveen Sindhu** · [GitHub](https://github.com/Naveen022004)
