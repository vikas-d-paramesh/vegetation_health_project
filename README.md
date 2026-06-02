# Vegetation Health Index Regression from Band Ratios

This repository contains a complete, academic-grade Machine Learning project to predict the **Normalized Difference Water Index (NDWI)** / **Water Stress Index** at the plot level using remote sensing vegetation indices (**NDVI**, **EVI**, **SAVI**). 

The project leverages a programmatically simulated multispectral satellite dataset modeling Sentinel-2 observations of crop plots across various agricultural regions of South Africa. It includes a comprehensive exploratory data analysis (EDA), data preprocessing (missing value imputation and outlier handling), feature correlation analysis, Gradient Boosting model development, and a detailed agronomic interpretation.

## Project Structure

```text
vegetation_health_ndwi/
├── README.md                           # Project overview and execution instructions
├── requirements.txt                    # Project dependencies
├── main.py                             # CLI orchestrator to run the entire pipeline
├── data/
│   └── crop_type_mapping_south_africa.csv  # Cleaned & preprocessed crop plot data
├── src/
│   ├── __init__.py
│   ├── data_generator.py               # Programmatic physical dataset generator
│   ├── data_preprocessor.py            # Missing value & outlier preprocessor
│   ├── model.py                        # Gradient Boosting Regressor & Evaluation
│   ├── visualizations.py              # Academic-grade figures generation
│   └── export_model_to_js.py          # Serializes tree ensemble to JavaScript
├── notebooks/
│   └── Vegetation_Health_Index_Regression.ipynb # Narrative-driven Jupyter Notebook
├── web/                                # INTERACTIVE WEB DASHBOARD
│   ├── index.html                      # Interactive dashboard HTML
│   ├── style.css                      # Premium dark-mode dashboard styling
│   ├── app.js                          # Real-time bindings, map, and gauge logic
│   └── model_ensemble.js              # Client-side 150 Decision Trees model
└── reports/
    ├── figures/                        # Output plots (.png format)
    │   ├── actual_vs_predicted.png     # Scatter plot of actual vs predicted NDWI
    │   ├── feature_importance.png     # Bar chart of feature contributions
    │   ├── correlation_heatmap.png     # Heatmap of Pearson coefficients
    │   └── feature_distributions.png   # Histograms and KDE curves of features
    └── academic_report.md             # Formal scientific project report
```

## Features and Vegetation Indices

1. **NDVI (Normalized Difference Vegetation Index)**: Measures photosynthetic activity and canopy greenness.
   $$NDVI = \frac{NIR - Red}{NIR + Red}$$
2. **EVI (Enhanced Vegetation Index)**: Optimizes the vegetation signal with improved sensitivity in high biomass regions and reduction in atmospheric and soil noise.
   $$EVI = G \times \frac{NIR - Red}{NIR + C_1 \times Red - C_2 \times Blue + L}$$
3. **SAVI (Soil-Adjusted Vegetation Index)**: Mitigates soil background influence using a correction factor $L = 0.5$.
   $$SAVI = \frac{(NIR - Red) \times (1 + L)}{NIR + Red + L}$$
4. **NDWI (Normalized Difference Water Index / Target Variable)**: Gao (1996) formulation to measure leaf liquid water content.
   $$NDWI = \frac{NIR - SWIR}{NIR + SWIR}$$

## Installation

To set up the project environment, ensure you have Python 3.8+ installed, then run:

```bash
pip install -r requirements.txt
```

## Execution

To execute the entire pipeline end-to-end, including dataset generation, preprocessing, model training, plot creation, and academic report compilation, run:

```bash
python main.py
```

This will:
- Generate the dataset in `data/`
- Preprocess the data and handle missingness/outliers
- Run the Exploratory Data Analysis and output figures to `reports/figures/`
- Train and tune the Gradient Boosting Regressor, printing evaluation metrics
- Produce a structured ZIP file `vegetation_health_ndwi.zip` ready for academic submission.

## Web Deployment Dashboard

The project includes a premium, interactive client-side web application showcasing real-time predictions directly in the browser! It loads the trained 150 Decision Trees, allowing you to manipulate index inputs and view water stress evaluations immediately with zero server latency.

To run the Web Deployment Dashboard:

### Option A: Open directly in Browser (No Server)
Double-click the HTML file directly:
```bash
# Path to open
web/index.html
```

### Option B: Run a Lightweight Local Server (Recommended)
You can launch a lightweight web server using Python's built-in module:
```bash
# From the project root folder
python -m http.server 8000 --directory web
```
Then, open your web browser and navigate to:  
👉 **`http://localhost:8000`**

### Option C: Run the Python Streamlit App (Recommended for Python/ML Evaluators)
We also provide a full Python-based Streamlit application! To install Streamlit and launch it, run:
```bash
# 1. Install dependencies (including Streamlit)
pip install -r requirements.txt

# 2. Run the Streamlit app
streamlit run app_streamlit.py
```
This will automatically launch the Streamlit frontend in your browser, running the actual scikit-learn Gradient Boosting model in real-time with beautiful diagnostics and charts!
