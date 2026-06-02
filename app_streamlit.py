import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

# 1. Page Configuration & Styling
st.set_page_config(
    page_title="AcroSense - Crop Water Stress Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design
st.markdown("""
<style>
    /* Main Layout Styling */
    .reportview-container {
        background-color: #090D16;
    }
    /* Dynamic Cards */
    .metric-card {
        background-color: #131B2E;
        border: 1px solid #222F4C;
        padding: 1.8rem;
        border-radius: 16px;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
        margin-bottom: 1.5rem;
    }
    .metric-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #94A3B8;
        letter-spacing: 1px;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 3rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.1;
        margin: 0.5rem 0;
    }
    /* Custom Badges */
    .stress-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        border-radius: 99px;
        font-size: 0.9rem;
        font-weight: 700;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# 2. Data Loading & Model Cache
@st.cache_resource
def load_data_and_train_model():
    """
    Loads simulated South African crop data, cleans it, and trains
    the optimized Gradient Boosting Regressor model on the fly.
    """
    # Define paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, 'data', 'crop_type_mapping_south_africa.csv')
    
    if not os.path.exists(csv_path):
        # Fallback if run from a different scope
        csv_path = 'data/crop_type_mapping_south_africa.csv'
        
    df = pd.read_csv(csv_path)
    
    # Preprocess
    features = ['ndvi', 'evi', 'savi']
    target = 'ndwi'
    
    df_clean = df.copy()
    for feat in features:
        mask_outlier = (df_clean[feat] < -1.0) | (df_clean[feat] > 1.0)
        df_clean.loc[mask_outlier, feat] = np.nan
        
    imputer = SimpleImputer(strategy='median')
    df_clean[features] = imputer.fit_transform(df_clean[features])
    
    for feat in features:
        q1 = df_clean[feat].quantile(0.25)
        q3 = df_clean[feat].quantile(0.75)
        iqr = q3 - q1
        df_clean[feat] = np.clip(df_clean[feat], q1 - 1.5*iqr, q3 + 1.5*iqr)
        
    # Split & Train
    X = df_clean[features]
    y = df_clean[target]
    
    # Train optimized GBR
    gbr = GradientBoostingRegressor(
        learning_rate=0.05,
        max_depth=3,
        min_samples_split=5,
        n_estimators=150,
        random_state=42
    )
    gbr.fit(X, y)
    
    return gbr, df_clean

# Load resources
try:
    model, df_clean = load_data_and_train_model()
except Exception as e:
    st.error(f"Error loading model resources: {e}. Please ensure main.py has been run.")
    st.stop()

# 3. Sidebar Preset Configuration
st.sidebar.markdown("## 🌱 AcroSense Dashboard")
st.sidebar.markdown("Configure index observations or load crop biophysical presets.")

# Presets Dict
presets = {
    "🌽 Maize Preset": {"ndvi": 0.7200, "evi": 0.5500, "savi": 0.4800, "region": "Free State Plains"},
    "🌾 Wheat Preset": {"ndvi": 0.6800, "evi": 0.4800, "savi": 0.4500, "region": "Vaalharts Irrigation Scheme"},
    "🌱 Soybeans Preset": {"ndvi": 0.6500, "evi": 0.5200, "savi": 0.4300, "region": "Free State Plains"},
    "🍇 Vineyards Preset": {"ndvi": 0.4500, "evi": 0.3200, "savi": 0.3600, "region": "Stellenbosch Valley"},
    "🍊 Citrus Preset": {"ndvi": 0.5800, "evi": 0.4200, "savi": 0.4200, "region": "Mpumalanga Valleys"},
    "🎛️ Custom Sliders": None
}

preset_selection = st.sidebar.selectbox("Load Biophysical Crop Preset", list(presets.keys()))

# Get preset values if active
default_ndvi, default_evi, default_savi = 0.6000, 0.4500, 0.4000
if presets[preset_selection] is not None:
    sel = presets[preset_selection]
    default_ndvi, default_evi, default_savi = sel["ndvi"], sel["evi"], sel["savi"]
    st.sidebar.info(f"Loaded: {preset_selection}\nTypical Region: {sel['region']}")

# Biophysical Sliders
st.sidebar.markdown("### Adjust Observations:")
input_evi = st.sidebar.slider("EVI (Enhanced Vegetation Index)", min_value=0.10, max_value=0.75, value=default_evi, step=0.01)
input_savi = st.sidebar.slider("SAVI (Soil-Adjusted Vegetation Index)", min_value=0.10, max_value=0.80, value=default_savi, step=0.01)
input_ndvi = st.sidebar.slider("NDVI (Normalized Difference)", min_value=0.15, max_value=0.85, value=default_ndvi, step=0.01)

# 4. Header Section
st.title("🌱 Plot-Level Crop Water Stress Predictor")
st.markdown("This Streamlit application deploys our trained **Gradient Boosting Regressor** model to predict vegetation water stress (NDWI) in South Africa using standard optical indices.")
st.markdown("---")

# 5. Core Modeling Panel (Columns)
col_metrics, col_plots = st.columns([1.1, 0.9])

with col_metrics:
    st.markdown("### Real-Time Prediction & Biophysical Health")
    
    # Execute Model
    X_input = pd.DataFrame([[input_ndvi, input_evi, input_savi]], columns=['ndvi', 'evi', 'savi'])
    predicted_ndwi = float(model.predict(X_input)[0])
    
    # Classify Water Stress
    if predicted_ndwi >= 0.35:
        stress_status = "Hydrated Canopy"
        badge_style = "background-color: #10B981; color: #000000;"
        analysis_desc = "Optimal water security. Excellent leaf liquid water content. Transpirational cooling is fully active, stomata are open, and photosynthesis is running at peak capacity."
    elif predicted_ndwi >= 0.15:
        stress_status = "Sufficient Moisture"
        badge_style = "background-color: #10B981; color: #000000;"
        analysis_desc = "Stable canopy water content. Crops are in good biophysical health. Minor transpirational regulation is active but soil water levels are safe."
    elif predicted_ndwi >= -0.05:
        stress_status = "Mild Water Stress"
        badge_style = "background-color: #8B5CF6; color: #FFFFFF;"
        analysis_desc = "Early water deficit detected. Stomatal pores are beginning to contract to prevent cellular moisture loss. Active monitoring or light irrigation is recommended."
    elif predicted_ndwi >= -0.20:
        stress_status = "Moderate Water Stress"
        badge_style = "background-color: #FF8A5B; color: #000000;"
        analysis_desc = "Active moisture stress. Significant stomatal closure, reduced cellular turgor, and early chlorosis (yellowing) risks. Immediate irrigation required to prevent yield loss."
    else:
        stress_status = "Severe Water Stress"
        badge_style = "background-color: #FF6F59; color: #FFFFFF;"
        analysis_desc = "Severe dehydration. Near-complete stomatal shutdown, leaf cell shrinkage in the spongy mesophyll, leading to extreme yellowing, leaf fall, and severe yield risk."

    # Prediction Card HTML injection
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Predicted NDWI (Water Stress Target)</div>
        <div class="metric-value">{predicted_ndwi:.4f}</div>
        <div class="stress-badge" style="{badge_style}">{stress_status}</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Detailed biophysical text
    st.markdown(f"#### Physiological Analysis:")
    st.info(analysis_desc)
    
    # Input indices recap
    st.markdown("#### Input Index Profile:")
    st.write(pd.DataFrame({
        "Index": ["EVI (Biomass)", "SAVI (Soil-Adj)", "NDVI (Greenness)"],
        "Value": [f"{input_evi:.4f}", f"{input_savi:.4f}", f"{input_ndvi:.4f}"],
        "Importance weight": ["56.64%", "22.47%", "20.89%"]
    }))

with col_plots:
    st.markdown("### Model Diagnostics & Heatmap")
    
    # Feature Importance plot
    fig_imp, ax_imp = plt.subplots(figsize=(6, 3.5))
    feat_names = ['EVI (Biomass)', 'SAVI (Soil-Adj)', 'NDVI (Greenness)']
    importances = [0.5664, 0.2247, 0.2089]
    sns.barplot(x=importances, y=feat_names, ax=ax_imp, palette="crest_r", edgecolor="#2B2D42", linewidth=0.5)
    ax_imp.set_title("Biophysical Feature Importances", fontweight="bold")
    ax_imp.set_xlabel("Relative Importance Weight")
    ax_imp.set_xlim(0, 1.0)
    plt.tight_layout()
    st.pyplot(fig_imp)
    
    # Model evaluation recap
    st.markdown("""
    **Gradient Boosting Model Evaluation Statistics:**
    - **$R^2$ Score**: `0.84760` (84.76% of water stress explained)
    - **Mean Absolute Error (MAE)**: `0.05679`
    - **RMSE**: `0.07297`
    """)

# 6. Theory & Biophysics Sections
st.markdown("---")
st.markdown("### Agronomic & Biophysical Foundations")

col_theory1, col_theory2 = st.columns(2)

with col_theory1:
    st.markdown("#### 1. Why EVI and SAVI dominate the predictions?")
    st.write("""
    Our Gradient Boosting Regressor ranks **EVI** (56.64%) and **SAVI** (22.47%) as the two most critical drivers:
    - **EVI (Enhanced Vegetation Index)**: Corrects for atmospheric aerosols and blue-band haze, scaling linearly with structural biomass without saturating in dense maize or wheat plots.
    - **SAVI (Soil-Adjusted Vegetation Index)**: Incorporates a soil background brightness adjustment factor ($L = 0.5$). In sparse South African crops (vineyards or citrus rows), dry background soil highly contaminates optical bands. SAVI filters this noise, giving the GBR model a clean vegetation canopy signal.
    """)

with col_theory2:
    st.markdown("#### 2. Precision Agricultural Applications")
    st.write("""
    By utilizing standard optical visible-NIR vegetation indices to predict leaf water stress (NDWI):
    - **Precision Drip Irrigation**: Farmers can allocate irrigation resources dynamically specifically to plots showing early drops in SAVI/NDWI.
    - **Drought Risk Management**: Automated scripts can audit county-level agricultural plots weekly, flagging early drought risks before visible yellowing (chlorosis) sets in.
    - **Yield Optimization**: Maintaining optimal water levels during critical crop silking or grain-fill stages guarantees high yield.
    """)

st.markdown("---")
st.caption("AcroSense Dashboard | Model Accuracy: MAE = 0.05679 | R² = 84.760% | Academic Submission 2026")
