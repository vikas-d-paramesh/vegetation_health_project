import os
import numpy as np
import pandas as pd

def generate_crop_data(num_plots=3000, random_seed=42):
    """
    Generates a physically realistic synthetic remote sensing dataset simulating
    crop plots in South Africa, including Maize, Wheat, Soybeans, Vineyards, and Citrus.
    
    The simulation models surface reflectance in Sentinel-2 bands:
    - B2 (Blue): high absorption by chlorophyll, low reflectance
    - B4 (Red): high absorption by chlorophyll in healthy vegetation
    - B8 (NIR): high cellular scattering in healthy vegetation
    - B11 (SWIR): high absorption by liquid water in leaves
    
    Indices computed:
    - NDVI: (B8 - B4) / (B8 + B4)
    - SAVI: (B8 - B4) * 1.5 / (B8 + B4 + 0.5)
    - EVI: 2.5 * (B8 - B4) / (B8 + 6.0 * B4 - 7.5 * B2 + 1.0)
    - NDWI: (B8 - B11) / (B8 + B11)
    """
    np.random.seed(random_seed)
    
    # 1. Define crop types and their relative proportions
    crop_types = ['Maize', 'Wheat', 'Soybeans', 'Vineyards', 'Citrus']
    crop_probs = [0.30, 0.25, 0.20, 0.15, 0.10]
    
    plots_crop = np.random.choice(crop_types, size=num_plots, p=crop_probs)
    
    # South African coordinates setup
    # Vaalharts Irrigation Scheme / Free State regions
    regions = {
        'Maize': {'lat': -27.8, 'lon': 26.2, 'scale': 0.8},
        'Wheat': {'lat': -29.1, 'lon': 27.5, 'scale': 0.6},
        'Soybeans': {'lat': -28.2, 'lon': 28.1, 'scale': 0.5},
        'Vineyards': {'lat': -33.6, 'lon': 18.9, 'scale': 0.4},  # Western Cape
        'Citrus': {'lat': -25.4, 'lon': 30.1, 'scale': 0.3}    # Mpumalanga
    }
    
    data = []
    
    for i in range(num_plots):
        crop = plots_crop[i]
        reg = regions[crop]
        
        # Spatial coordinate generation with small Gaussian noise
        lat = reg['lat'] + np.random.normal(0, 0.15 * reg['scale'])
        lon = reg['lon'] + np.random.normal(0, 0.15 * reg['scale'])
        
        # 2. Latent biophysical variables
        # Vigor (h) represents biomass and canopy greenness
        # Soil moisture status (s) represents water availability
        if crop == 'Maize':
            h = np.random.beta(5, 2)       # High summer biomass
            s = np.random.beta(6, 2)       # Mostly irrigated
        elif crop == 'Wheat':
            h = np.random.beta(4, 2)       # High winter/spring biomass
            s = np.random.beta(5, 2)       # Irrigated & dryland mix
        elif crop == 'Soybeans':
            h = np.random.beta(4, 3)       # Moderate-high biomass
            s = np.random.beta(5, 3)
        elif crop == 'Vineyards':
            h = np.random.beta(2, 3)       # Row-crop structure (lower canopy fraction)
            s = np.random.beta(4, 3)       # Controlled drip-irrigation
        else: # Citrus
            h = np.random.beta(3.5, 2)     # Evergreen orchard
            s = np.random.beta(6, 2)       # Strongly irrigated
            
        # 3. Simulate surface reflectance bands (with noise)
        # Red band (B4): Decreases as vigor (chlorophyll absorption) increases
        b4_soil = 0.18  # base soil reflectance
        b4_veg = 0.02   # pure vegetation reflectance
        b4 = b4_soil - (b4_soil - b4_veg) * h + np.random.normal(0, 0.01)
        b4 = np.clip(b4, 0.01, 0.30)
        
        # Blue band (B2): Correlated with Red but lower range
        b2 = 0.4 * b4 + np.random.normal(0, 0.005)
        b2 = np.clip(b2, 0.005, 0.15)
        
        # NIR band (B8): Increases strongly with vegetation vigor (spongy mesophyll scattering)
        b8_soil = 0.15
        b8_veg = 0.62
        b8 = b8_soil + (b8_veg - b8_soil) * h + np.random.normal(0, 0.02)
        b8 = np.clip(b8, 0.05, 0.85)
        
        # SWIR band (B11): Strongly absorbed by water in leaves.
        # Decreases with vigor (more leaves) and soil moisture (more water)
        b11_dry_soil = 0.38
        b11_wet_veg = 0.06
        # Combined effect of vegetation cover and water status
        b11 = b11_dry_soil - 0.15 * h - 0.15 * s + np.random.normal(0, 0.015)
        b11 = np.clip(b11, 0.02, 0.45)
        
        # 4. Calculate vegetation indices
        ndvi = (b8 - b4) / (b8 + b4)
        savi = (b8 - b4) * 1.5 / (b8 + b4 + 0.5)
        evi = 2.5 * (b8 - b4) / (b8 + 6.0 * b4 - 7.5 * b2 + 1.0)
        ndwi = (b8 - b11) / (b8 + b11)
        
        data.append({
            'plot_id': f'ZA_PLOT_{i+1:04d}',
            'latitude': lat,
            'longitude': lon,
            'crop_type': crop,
            'blue': b2,
            'red': b4,
            'nir': b8,
            'swir': b11,
            'ndvi': ndvi,
            'savi': savi,
            'evi': evi,
            'ndwi': ndwi
        })
        
    df = pd.DataFrame(data)
    
    # 5. Inject 3% controlled missing values (NaN) in input features
    # Select subset of indices for missingness
    features_to_miss = ['ndvi', 'savi', 'evi']
    for feat in features_to_miss:
        mask = np.random.rand(num_plots) < 0.03
        df.loc[mask, feat] = np.nan
        
    # 6. Inject 1% extreme outliers (sensor saturation, anomalies)
    # 0.5% high outliers, 0.5% low outliers
    num_outliers = int(num_plots * 0.01)
    outlier_indices = np.random.choice(num_plots, size=num_outliers, replace=False)
    
    for idx in outlier_indices[:num_outliers//2]:
        # High non-physical outliers
        df.loc[idx, 'ndvi'] = np.random.uniform(2.5, 4.0)
        df.loc[idx, 'evi'] = np.random.uniform(3.0, 5.0)
        df.loc[idx, 'savi'] = np.random.uniform(2.0, 3.5)
        
    for idx in outlier_indices[num_outliers//2:]:
        # Low non-physical outliers
        df.loc[idx, 'ndvi'] = np.random.uniform(-3.5, -2.0)
        df.loc[idx, 'evi'] = np.random.uniform(-4.0, -2.5)
        df.loc[idx, 'savi'] = np.random.uniform(-3.0, -1.8)
        
    return df

def generate_and_save_dataset(output_dir='data', num_plots=3000):
    """
    Orchestrates the generation and save processes.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = generate_crop_data(num_plots=num_plots)
    output_path = os.path.join(output_dir, 'crop_type_mapping_south_africa.csv')
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Dataset successfully generated at: {output_path}")
    print(f"Shape: {df.shape}")
    print(f"Missing NDVI count: {df['ndvi'].isna().sum()}")
    print(f"Dataset summary stats (NDVI max/min): {df['ndvi'].max()} / {df['ndvi'].min()}")
    return output_path

if __name__ == '__main__':
    # When run directly, generate data in the parent project directory
    import sys
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    generate_and_save_dataset(output_dir=data_dir)
