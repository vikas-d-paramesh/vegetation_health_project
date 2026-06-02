import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

class DataPreprocessor:
    """
    A professional data cleaning and preprocessing pipeline for remote sensing indices.
    """
    def __init__(self, features=['ndvi', 'evi', 'savi'], target='ndwi', random_seed=42):
        self.features = features
        self.target = target
        self.random_seed = random_seed
        self.imputer = SimpleImputer(strategy='median')
        self.iqr_bounds = {}
        
    def fit_transform(self, df):
        """
        Cleans, imputes, and caps outliers in the input dataframe.
        """
        df_clean = df.copy()
        
        # 1. Handle Extreme Non-Physical Anomalies
        # Spectral indices like NDVI, SAVI, EVI are theoretically bound within [-1.0, 1.0].
        # Any value outside this physical range is a sensor artifact or cloud contamination.
        # We replace them with NaN so that they are imputed together with other missing values.
        for feat in self.features:
            mask_outlier = (df_clean[feat] < -1.0) | (df_clean[feat] > 1.0)
            df_clean.loc[mask_outlier, feat] = np.nan
            
        # 2. Impute Missing Values (using median)
        df_clean[self.features] = self.imputer.fit_transform(df_clean[self.features])
        
        # 3. Handle Distributional Outliers (using Interquartile Range - IQR)
        # We clip outliers to [Q1 - 1.5*IQR, Q3 + 1.5*IQR] to preserve records
        # while removing the leverage of statistical anomalies on the regressor.
        for feat in self.features:
            q1 = df_clean[feat].quantile(0.25)
            q3 = df_clean[feat].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr
            
            # Store bounds for test set transformation
            self.iqr_bounds[feat] = (lower_bound, upper_bound)
            
            # Clip values
            df_clean[feat] = np.clip(df_clean[feat], lower_bound, upper_bound)
            
        # Also clean the target NDWI if it has missing values or outliers (though target is usually clean)
        if df_clean[self.target].isna().sum() > 0:
            target_imputer = SimpleImputer(strategy='median')
            df_clean[[self.target]] = target_imputer.fit_transform(df_clean[[self.target]])
            
        return df_clean
        
    def split_data(self, df_clean, test_size=0.20):
        """
        Splits preprocessed data into training and testing sets (80:20).
        """
        X = df_clean[self.features]
        y = df_clean[self.target]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed
        )
        
        return X_train, X_test, y_train, y_test

def preprocess_pipeline(file_path):
    """
    Convenience function to run the full preprocessing pipeline.
    """
    df = pd.read_csv(file_path)
    print(f"[PREPROCESS] Loaded raw dataset from {file_path}. Shape: {df.shape}")
    
    preprocessor = DataPreprocessor()
    df_clean = preprocessor.fit_transform(df)
    
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_clean)
    
    print(f"[PREPROCESS] Cleaned data and split completed:")
    print(f"  Training set size: {X_train.shape[0]} samples")
    print(f"  Testing set size: {X_test.shape[0]} samples")
    
    return df_clean, X_train, X_test, y_train, y_test, preprocessor

if __name__ == '__main__':
    # Test preprocessor
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(base_dir, 'data', 'crop_type_mapping_south_africa.csv')
    if os.path.exists(file_path):
        preprocess_pipeline(file_path)
    else:
        print("[ERROR] Dataset not found! Run data_generator.py first.")
