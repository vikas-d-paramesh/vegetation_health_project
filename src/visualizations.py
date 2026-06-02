import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

# Define a premium, cohesive color palette
PRIMARY_COLOR = "#0B6623"   # Forest Green
SECONDARY_COLOR = "#4B9CD3" # Sky Blue
ACCENT_COLOR = "#FF6F59"    # Coral Accent
DARK_NEUTRAL = "#2B2D42"    # Charcoal Gray
LIGHT_NEUTRAL = "#F4F5F7"   # Warm White
SEABORN_PALETTE = "crest"

def set_style():
    """
    Sets modern, premium, and clean styling parameters for all Matplotlib/Seaborn plots.
    """
    sns.set_theme(style="whitegrid")
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 14,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.titlesize': 16,
        'axes.titlepad': 15,
        'axes.labelpad': 10,
        'grid.color': '#E2E8F0',
        'grid.linewidth': 0.5,
        'figure.facecolor': '#FFFFFF',
        'axes.facecolor': '#FFFFFF',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.8
    })

def plot_correlation_heatmap(df, features, target, output_path):
    """
    Generates and saves a premium correlation heatmap between features and target.
    """
    set_style()
    plt.figure(figsize=(8, 6))
    
    cols = features + [target]
    # Rename features for professional display
    name_map = {
        'ndvi': 'NDVI (Greenness)',
        'evi': 'EVI (Enhanced)',
        'savi': 'SAVI (Soil-Adj)',
        'ndwi': 'NDWI (Water Content)'
    }
    temp_df = df[cols].rename(columns=name_map)
    corr_matrix = temp_df.corr(method='pearson')
    
    # Custom divergent palette
    cmap = sns.diverging_palette(220, 130, as_cmap=True)
    
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    sns.heatmap(
        corr_matrix, 
        annot=True, 
        fmt=".3f", 
        cmap=cmap, 
        center=0,
        vmax=1.0, 
        vmin=-1.0,
        square=True, 
        linewidths=1.5, 
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation Coefficient (r)"},
        mask=mask
    )
    
    plt.title("Pearson Correlation Analysis Matrix", fontweight='bold', fontsize=14)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Correlation heatmap saved to {output_path}")

def plot_feature_distributions(df, columns, output_path):
    """
    Generates a 2x2 grid of feature distributions showing KDE and histograms.
    """
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    labels = {
        'ndvi': 'NDVI (Normalized Difference Vegetation Index)',
        'evi': 'EVI (Enhanced Vegetation Index)',
        'savi': 'SAVI (Soil-Adjusted Vegetation Index)',
        'ndwi': 'NDWI (Normalized Difference Water Index)'
    }
    
    colors = [PRIMARY_COLOR, SECONDARY_COLOR, "#8B5CF6", ACCENT_COLOR]
    
    for i, col in enumerate(columns):
        ax = axes[i]
        sns.histplot(
            df[col].dropna(), 
            kde=True, 
            ax=ax, 
            color=colors[i],
            edgecolor='white',
            linewidth=0.8,
            stat="density",
            alpha=0.6
        )
        ax.set_title(f"Distribution of {col.upper()}", fontweight='bold', fontsize=12)
        ax.set_xlabel(labels.get(col, col), fontsize=10)
        ax.set_ylabel("Density", fontsize=10)
        
    plt.suptitle("Spectral Index Histograms and Density Estimations", fontweight='bold', fontsize=15, y=0.98)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Feature distributions saved to {output_path}")

def plot_actual_vs_predicted(y_true, y_pred, output_path, r2_score, mae_score):
    """
    Generates a beautiful scatter plot of Actual vs. Predicted values.
    """
    set_style()
    plt.figure(figsize=(8, 8))
    
    # Beautiful scatter plot with transparency
    sns.scatterplot(
        x=y_true, 
        y=y_pred, 
        color=PRIMARY_COLOR, 
        alpha=0.4, 
        edgecolor='none',
        s=40
    )
    
    # 1:1 Perfect Prediction Line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot(
        [min_val, max_val], [min_val, max_val], 
        color=ACCENT_COLOR, 
        linestyle='--', 
        linewidth=2, 
        label='1:1 Ideal Fit Line'
    )
    
    # Regression Fit line of predictions
    sns.regplot(
        x=y_true, 
        y=y_pred, 
        scatter=False, 
        color=SECONDARY_COLOR, 
        line_kws={"linewidth": 2},
        label='Model Fit Line'
    )
    
    plt.xlabel("Actual NDWI (Water Stress Index)", fontweight='bold')
    plt.ylabel("Predicted NDWI (Water Stress Index)", fontweight='bold')
    plt.title("Actual vs. Predicted NDWI Regression Analysis", fontweight='bold', fontsize=14)
    
    # Text box with key metrics
    textstr = '\n'.join((
        r'$R^2 = %.4f$' % (r2_score, ),
        r'$\mathrm{MAE} = %.4f$' % (mae_score, )
    ))
    props = dict(boxstyle='round', facecolor=LIGHT_NEUTRAL, edgecolor='#CBD5E1', alpha=0.9)
    plt.gca().text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
            verticalalignment='top', bbox=props)
            
    plt.legend(loc="lower right", frameon=True, edgecolor='#CBD5E1')
    plt.xlim(min_val - 0.05, max_val + 0.05)
    plt.ylim(min_val - 0.05, max_val + 0.05)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Actual vs Predicted NDWI plot saved to {output_path}")

def plot_feature_importances(feature_names, importances, output_path):
    """
    Generates a professional feature importance horizontal bar chart.
    """
    set_style()
    plt.figure(figsize=(8, 5))
    
    # Professional label mapping
    name_map = {
        'ndvi': 'NDVI (Canopy Vigor)',
        'savi': 'SAVI (Soil-Corrected Vigor)',
        'evi': 'EVI (Atmosphere-Corrected Vigor)'
    }
    display_names = [name_map.get(f, f) for f in feature_names]
    
    # Create DataFrame and sort
    feat_imp_df = pd.DataFrame({
        'Feature': display_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=True)
    
    # Plot using a beautiful custom palette
    sns.barplot(
        x='Importance', 
        y='Feature', 
        data=feat_imp_df, 
        palette="crest_r",
        edgecolor=DARK_NEUTRAL,
        linewidth=0.5
    )
    
    # Add values on the bars
    for i, val in enumerate(feat_imp_df['Importance']):
        plt.text(
            val + 0.01, i, 
            f"{val:.2%}", 
            va='center', 
            fontweight='bold', 
            fontsize=10,
            color=DARK_NEUTRAL
        )
        
    plt.xlabel("Relative Importance Score", fontweight='bold')
    plt.ylabel("Vegetation Indices", fontweight='bold')
    plt.title("Biophysical Feature Importance in NDWI Prediction", fontweight='bold', fontsize=14)
    plt.xlim(0, 1.1)  # Padding for label text
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[VISUALIZATION] Feature importance plot saved to {output_path}")
