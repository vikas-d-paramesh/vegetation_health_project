import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class VegetationModel:
    """
    Manages the Gradient Boosting model training, parameter optimization,
    and evaluation.
    """
    def __init__(self, random_seed=42):
        self.random_seed = random_seed
        self.model = None
        self.best_params = None
        self.feature_names = None
        
    def train_and_optimize(self, X_train, y_train):
        """
        Optimizes a Gradient Boosting Regressor using 5-fold grid search cross-validation.
        """
        self.feature_names = list(X_train.columns)
        
        # Base model
        gbr = GradientBoostingRegressor(random_state=self.random_seed)
        
        # Hyperparameter search grid
        param_grid = {
            'n_estimators': [50, 100, 150],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 4, 5],
            'min_samples_split': [2, 5]
        }
        
        print("[MODEL] Starting Hyperparameter Optimization using 5-Fold Cross-Validation...")
        grid_search = GridSearchCV(
            estimator=gbr,
            param_grid=param_grid,
            cv=5,
            scoring='r2',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.model = grid_search.best_estimator_
        self.best_params = grid_search.best_params_
        
        print(f"[MODEL] Optimization Complete. Best Parameters found:")
        for param, val in self.best_params.items():
            print(f"  - {param}: {val}")
            
        return self.model
        
    def evaluate(self, X_test, y_test):
        """
        Evaluates the model on the test set and calculates key metrics:
        MAE, MSE, RMSE, R2.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet. Call train_and_optimize first.")
            
        y_pred = self.model.predict(X_test)
        
        # Calculations
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2
        }
        
        print("\n[MODEL EVALUATION] Testing Set Performance Metrics:")
        print(f"  - Mean Absolute Error (MAE):       {mae:.5f}")
        print(f"  - Mean Squared Error (MSE):        {mse:.5f}")
        print(f"  - Root Mean Squared Error (RMSE):  {rmse:.5f}")
        print(f"  - Coefficient of Determination (R²): {r2:.5f}")
        
        return metrics, y_pred
        
    def get_feature_importances(self):
        """
        Retrieves feature importances and returns them in a sorted DataFrame.
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet.")
            
        importances = self.model.feature_importances_
        
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)
        
        print("\n[FEATURE IMPORTANCE] Feature contributions to NDWI:")
        for idx, row in importance_df.iterrows():
            print(f"  - {row['Feature'].upper()}: {row['Importance']:.2%}")
            
        return importance_df

if __name__ == '__main__':
    # Test model code
    print("[TEST] Running model.py test...")
    # Create simple dummy datasets to verify logic
    np.random.seed(42)
    X = pd.DataFrame(np.random.rand(100, 3), columns=['ndvi', 'evi', 'savi'])
    y = X['ndvi'] * 0.6 + X['savi'] * 0.3 + np.random.normal(0, 0.05, 100)
    
    vm = VegetationModel()
    vm.train_and_optimize(X, y)
    metrics, y_pred = vm.evaluate(X, y)
    vm.get_feature_importances()
