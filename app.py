from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from app_utils import (
    CROPS,
    ENVIRONMENT_COLUMNS,
    create_samples,
    chronological_split,
    load_faostat_yields,
    merge_yield_and_weather,
)
from src.nasa_power_environment import download_india_multiregion_environmental_data

st.set_page_config(
    page_title="Crop Yield Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.7rem; padding-bottom: 2.5rem; max-width: 1440px;}
      [data-testid="stMetric"] {background: rgba(128,128,128,.08); padding: 14px 16px; border-radius: 12px;}
      .hero {padding: 1.35rem 1.5rem; border: 1px solid rgba(128,128,128,.22);
             border-radius: 16px; margin-bottom: 1.2rem;
             background: linear-gradient(120deg, rgba(31,119,91,.12), rgba(67,110,180,.08));}
      .muted {color: #808080; font-size: .92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌾 Crop Yield Intelligence")
st.markdown(
    '<div class="hero"><h3>Temporal learning with real agricultural and climate data</h3>'
    '<p>Explore India crop-yield history, NASA POWER environmental patterns, and '
    'chronological model evaluation for Wheat, Rice, and Maize.</p>'
    '<p class="muted">Research prototype · National-level data · Experimental model results</p></div>',
    unsafe_allow_html=True,
)

@st.cache_data(show_spinner=False, ttl=24 * 60 * 60)
def cached_yields(data_version: int = 3):
    # Bump this cache key when yield normalization logic changes.
    return load_faostat_yields()

@st.cache_data(show_spinner=False, ttl=7 * 24 * 60 * 60)
def cached_weather(start_year: int, end_year: int):
    return download_india_multiregion_environmental_data(start_year, end_year)

@st.cache_data(show_spinner=False)
def cached_merge(yields: pd.DataFrame, weather: pd.DataFrame):
    return merge_yield_and_weather(yields, weather)

with st.sidebar:
    st.header("Data settings")
    st.caption("The app retrieves public FAOSTAT and NASA POWER data.")
    start_year = st.number_input("NASA POWER start year", min_value=1981, max_value=2025, value=2000)
    end_year = st.number_input("NASA POWER end year", min_value=int(start_year), max_value=2025, value=2024)
    load_clicked = st.button("Load / refresh real data", type="primary", use_container_width=True)
    st.divider()
    st.caption("Weather inputs use an equally weighted multi-region sample across India, not one central coordinate. The sample is an exploratory proxy, not an area-weighted national climate estimate or crop-specific weather dataset.")
    with st.expander("Weather sample locations"):
        st.dataframe(pd.DataFrame([
            {"Region": "Northwest", "Latitude": 30.90, "Longitude": 75.85},
            {"Region": "North-central", "Latitude": 26.85, "Longitude": 80.95},
            {"Region": "Central", "Latitude": 21.15, "Longitude": 79.09},
            {"Region": "South-central", "Latitude": 17.39, "Longitude": 78.49},
            {"Region": "Southern", "Latitude": 12.97, "Longitude": 77.59},
        ]), hide_index=True, use_container_width=True)

if load_clicked:
    st.session_state.pop("crop_data", None)
    st.session_state.pop("training_result", None)
    try:
        with st.spinner("Downloading FAOSTAT yield data…"):
            yield_data = cached_yields(3)
        with st.spinner("Retrieving NASA POWER daily observations and aggregating by year. This can take several minutes…"):
            weather_data = cached_weather(int(start_year), int(end_year))
        merged_data = cached_merge(yield_data, weather_data)
        st.session_state["crop_data"] = merged_data
        st.session_state["loaded_settings"] = (int(start_year), int(end_year), "india_multiregion_sample")
        st.success(f"Loaded {len(merged_data):,} matched crop-year records.")
    except Exception as exc:
        st.error(f"Data loading failed: {exc}")
        st.info("Check the network connection and try a shorter NASA POWER year range. Cached successful downloads are reused.")

data = st.session_state.get("crop_data")
if data is None:
    st.info("Choose the data range in the sidebar and select **Load / refresh real data** to begin.")
    st.markdown("### What this dashboard contains")
    col1, col2, col3 = st.columns(3)
    col1.markdown("**📈 Yield explorer**\n\nCompare annual yields across the three study crops.")
    col2.markdown("**🌦️ Climate explorer**\n\nInspect annual temperature, rainfall, humidity, and solar radiation.")
    col3.markdown("**🧠 Model evaluation**\n\nTrain LSTM and Ridge models on a chronological split and compare genuine test metrics.")
    st.stop()

data = data.copy()
available_crops = [crop for crop in CROPS if crop in data["crop"].unique()]
if not available_crops:
    st.error("No supported crop records overlap the selected NASA POWER period.")
    st.stop()

years = data["year"]
latest_year = int(years.max())
selected_crop = st.sidebar.selectbox("Crop", available_crops)
crop_data = data.loc[data["crop"].eq(selected_crop)].sort_values("year")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Crop-year records", f"{len(data):,}")
m2.metric("Crops available", str(len(available_crops)))
m3.metric("Latest matched year", str(latest_year))
m4.metric("Mean yield", f"{crop_data['yield_tonnes_per_ha'].mean():.2f} t/ha")

tab_yield, tab_climate, tab_model, tab_data = st.tabs(
    ["📈 Yield explorer", "🌦️ Climate explorer", "🧠 Model evaluation", "🗂️ Data"]
)

with tab_yield:
    st.subheader(f"{selected_crop} — annual yield in India")
    fig = px.line(
        crop_data, x="year", y="yield_tonnes_per_ha", markers=True,
        labels={"year": "Year", "yield_tonnes_per_ha": "Yield (tonnes/hectare)"},
        title="FAOSTAT reported yield",
    )
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Yield observations are national-level FAOSTAT records, not measurements at the selected NASA POWER coordinate.")
    summary = crop_data["yield_tonnes_per_ha"].describe().rename("Yield (t/ha)").to_frame()
    st.dataframe(summary, use_container_width=True)

with tab_climate:
    st.subheader("Annual environmental indicators")
    climate_labels = {
        "T2M": "Temperature (°C)",
        "PRECTOTCORR": "Precipitation (mm/year)",
        "RH2M": "Relative humidity (%)",
        "ALLSKY_SFC_SW_DWN": "Solar radiation (NASA POWER units)",
    }
    climate_metric = st.selectbox("Environmental variable", list(climate_labels), format_func=lambda x: climate_labels[x])
    fig = px.area(
        data.drop_duplicates("year").sort_values("year"),
        x="year", y=climate_metric, markers=True,
        labels={"year": "Year", climate_metric: climate_labels[climate_metric]},
        title=climate_labels[climate_metric],
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Weather charts show an equally weighted mean across five representative point samples. This is broader than a single point, but it is not a crop-area-weighted national average.")

with tab_model:
    st.subheader("Chronological model comparison")
    st.warning(
        "This is a research evaluation on held-out historical years, not a validated forecast for a future year. "
        "The dashboard does not invent future weather inputs or claim operational accuracy."
    )
    sequence_length = st.select_slider("Historical input window (years)", options=[3, 4, 5], value=3)
    epochs = st.slider("Maximum LSTM epochs", min_value=10, max_value=120, value=60, step=10)
    if st.button("Train and evaluate models", type="primary"):
        try:
            with st.spinner("Preparing consecutive-year sequences…"):
                X, y, target_years, crop_ids, crop_names = create_samples(data, sequence_length)
                if len(X) < 20:
                    raise ValueError(f"Only {len(X)} valid samples were created; at least 20 are required.")
                train_mask, test_mask = chronological_split(target_years)
                feature_scaler = StandardScaler()
                steps, feature_count = X.shape[1], X.shape[2]
                X_train = feature_scaler.fit_transform(
                    X[train_mask].reshape(-1, feature_count)
                ).reshape(train_mask.sum(), steps, feature_count)
                X_test = feature_scaler.transform(
                    X[test_mask].reshape(-1, feature_count)
                ).reshape(test_mask.sum(), steps, feature_count)
                target_scaler = StandardScaler()
                y_train = target_scaler.fit_transform(y[train_mask].reshape(-1, 1)).ravel()
                y_test = y[test_mask]
            with st.spinner("Training LSTM and Ridge baseline…"):
                import tensorflow as tf
                from tensorflow.keras import Sequential
                from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
                from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
                from tensorflow.keras.optimizers import Adam
                from tensorflow.keras.regularizers import l2

                tf.keras.utils.set_random_seed(42)
                tf.keras.backend.clear_session()
                model = Sequential([
                    Input(shape=(steps, feature_count)),
                    LSTM(16, dropout=0.10, kernel_regularizer=l2(1e-4)),
                    Dense(8, activation="relu", kernel_regularizer=l2(1e-4)),
                    Dropout(0.10),
                    Dense(1),
                ])
                model.compile(
                    optimizer=Adam(learning_rate=3e-4, clipnorm=1.0),
                    loss="huber", metrics=["mae"],
                )
                validation_size = max(2, int(len(X_train) * 0.2))
                if len(X_train) - validation_size < 2:
                    raise ValueError("Not enough training samples for an internal validation split.")
                callbacks = [
                    EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, min_delta=1e-4),
                    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6, min_lr=1e-5),
                ]
                model.fit(
                    X_train[:-validation_size], y_train[:-validation_size],
                    validation_data=(X_train[-validation_size:], y_train[-validation_size:]),
                    epochs=epochs, batch_size=min(8, len(X_train) - validation_size),
                    shuffle=False, verbose=0, callbacks=callbacks,
                )
                lstm_scaled = model.predict(X_test, verbose=0).reshape(-1, 1)
                lstm_pred = target_scaler.inverse_transform(lstm_scaled).ravel()
                ridge = Ridge(alpha=10.0)
                ridge.fit(X_train.reshape(len(X_train), -1), y[train_mask])
                ridge_pred = ridge.predict(X_test.reshape(len(X_test), -1))

            def metrics(actual, predicted):
                actual = np.asarray(actual, dtype=float)
                predicted = np.asarray(predicted, dtype=float)
                nonzero = np.abs(actual) > 1e-8
                return {
                    "MAE (t/ha)": mean_absolute_error(actual, predicted),
                    "RMSE (t/ha)": np.sqrt(mean_squared_error(actual, predicted)),
                    "MAPE (%)": (
                        float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)
                        if nonzero.any() else float("nan")
                    ),
                    "Mean bias (t/ha)": float(np.mean(predicted - actual)),
                    "R²": r2_score(actual, predicted) if len(actual) > 1 else float("nan"),
                }

            scores = pd.DataFrame(
                {"LSTM": metrics(y_test, lstm_pred), "Ridge": metrics(y_test, ridge_pred)}
            ).T
            test_crop_names = np.asarray(crop_names, dtype=object)[crop_ids[test_mask]]
            test_years = target_years[test_mask]
            predictions = pd.DataFrame({
                "sample_id": [
                    f"IND-{crop.upper()}-{year}"
                    for crop, year in zip(test_crop_names, test_years)
                ],
                "crop": test_crop_names,
                "year": test_years,
                "yield_geography": "India (national)",
                "yield_unit": "tonnes/hectare",
                "weather_source": "NASA POWER five-point India sample; equally weighted",
                "weather_sample_locations": "Punjab; Uttar Pradesh; Maharashtra; Telangana; Karnataka",
                "weather_spatial_aggregation": "unweighted mean across available point samples",
                "actual_yield_t_ha": y_test,
                "lstm_predicted_yield_t_ha": lstm_pred,
                "ridge_predicted_yield_t_ha": ridge_pred,
            }).sort_values(["crop", "year"]).reset_index(drop=True)

            per_crop_rows = []
            for crop_name, crop_predictions in predictions.groupby("crop", sort=True):
                for model_name, prediction_column in (
                    ("LSTM", "lstm_predicted_yield_t_ha"),
                    ("Ridge", "ridge_predicted_yield_t_ha"),
                ):
                    crop_scores = metrics(
                        crop_predictions["actual_yield_t_ha"],
                        crop_predictions[prediction_column],
                    )
                    per_crop_rows.append({
                        "Crop": crop_name,
                        "Model": model_name,
                        "Test samples": len(crop_predictions),
                        **crop_scores,
                    })
            per_crop_scores = pd.DataFrame(per_crop_rows)
            st.session_state["training_result"] = {
                "scores": scores, "predictions": predictions,
                "per_crop_scores": per_crop_scores,
                "train_count": int(train_mask.sum()), "test_count": int(test_mask.sum()),
                "sequence_length": sequence_length,
            }
            st.success("Training and historical evaluation completed.")
        except Exception as exc:
            st.error(f"Training could not be completed: {exc}")
            st.info("Check that the selected period contains enough consecutive crop-yield and weather years. If the error persists, open Streamlit Cloud logs and share the full traceback.")

    result = st.session_state.get("training_result")
    if result:
        st.caption(
            f"Training samples: {result['train_count']} · Test samples: {result['test_count']} · "
            f"Input window: {result['sequence_length']} years"
        )
        st.dataframe(result["scores"].style.format("{:.4f}"), use_container_width=True)
        st.caption(
            "Mean bias is prediction minus actual: negative values indicate underprediction. "
            "MAPE is shown as a percentage. Metrics describe this historical test split only."
        )
        st.subheader("Per-crop test diagnostics")
        st.dataframe(
            result["per_crop_scores"].style.format({
                "MAE (t/ha)": "{:.3f}", "RMSE (t/ha)": "{:.3f}",
                "MAPE (%)": "{:.2f}", "Mean bias (t/ha)": "{:+.3f}", "R²": "{:.3f}",
            }),
            use_container_width=True,
            hide_index=True,
        )
        st.subheader("Actual vs predicted yield by crop")
        comparison = result["predictions"].melt(
            id_vars=["sample_id", "crop", "year"],
            value_vars=[
                "actual_yield_t_ha",
                "lstm_predicted_yield_t_ha",
                "ridge_predicted_yield_t_ha",
            ],
            var_name="series",
            value_name="yield_t_ha",
        )
        comparison["series"] = comparison["series"].map({
            "actual_yield_t_ha": "Actual",
            "lstm_predicted_yield_t_ha": "LSTM",
            "ridge_predicted_yield_t_ha": "Ridge",
        })
        st.plotly_chart(
            px.line(
                comparison, x="year", y="yield_t_ha", color="series",
                facet_col="crop", markers=True,
                title="Held-out historical test predictions by crop",
                labels={"yield_t_ha": "Yield (tonnes/hectare)", "year": "Target year"},
                hover_data=["sample_id"],
            ),
            use_container_width=True,
        )
        st.caption(
            "The model is trained across all available crops; this export includes every crop in the held-out test split, "
            "not only the crop selected in the sidebar."
        )
        st.dataframe(result["predictions"], use_container_width=True, hide_index=True)
        st.download_button(
            "Download test predictions (CSV)",
            result["predictions"].to_csv(index=False).encode("utf-8"),
            file_name="india_all_crops_historical_test_predictions.csv",
            mime="text/csv",
        )
    else:
        st.info("Select **Train and evaluate models** to run the LSTM and Ridge comparison. Training is not triggered automatically.")

with tab_data:
    st.subheader("Matched dataset")
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button(
        "Download matched crop + climate data (CSV)",
        data.to_csv(index=False).encode("utf-8"),
        file_name="india_crop_yield_nasa_power_annual.csv",
        mime="text/csv",
    )
    st.caption("Sources: FAOSTAT Crops and livestock products; NASA POWER Daily Point API. Five representative points are averaged equally for each year. The sample is not area-weighted and is not a substitute for state/district crop-weather data.")
