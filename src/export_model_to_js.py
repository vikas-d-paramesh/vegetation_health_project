import os
import json
import numpy as np
import pandas as pd
from src.data_preprocessor import preprocess_pipeline
from src.model import VegetationModel

def serialize_tree_node(tree, node_idx):
    """
    Recursively serializes a decision tree node from scikit-learn.
    """
    left_child = int(tree.children_left[node_idx])
    right_child = int(tree.children_right[node_idx])
    
    # If left and right child are both -1, it's a leaf node
    if left_child == -1 and right_child == -1:
        leaf_value = float(tree.value[node_idx][0][0])
        return {
            "leaf": True,
            "value": leaf_value
        }
    else:
        split_feature = int(tree.feature[node_idx])
        split_threshold = float(tree.threshold[node_idx])
        return {
            "leaf": False,
            "feature_idx": split_feature,
            "threshold": split_threshold,
            "left": serialize_tree_node(tree, left_child),
            "right": serialize_tree_node(tree, right_child)
        }

def export_model_to_js(model_wrapper, output_dir='web'):
    """
    Extracts the scikit-learn GradientBoostingRegressor parameters
    and compiles them into a JavaScript file for client-side evaluation.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    gbr = model_wrapper.model
    if gbr is None:
        raise ValueError("Model has not been trained or loaded.")
        
    # Extract initial constant prediction (DumyRegressor mean constant value)
    init_val = float(gbr.init_.constant_[0][0])
    learning_rate = float(gbr.learning_rate)
    
    # Extract all optimized decision trees
    serialized_trees = []
    # shape of estimators_ is (n_estimators, 1) for regression
    for i in range(len(gbr.estimators_)):
        tree_regressor = gbr.estimators_[i][0]
        # tree_regressor.tree_ is the underlying C tree structure
        tree_root = serialize_tree_node(tree_regressor.tree_, 0)
        serialized_trees.append(tree_root)
        
    js_content = f"""// Auto-generated client-side Gradient Boosting Regressor model
// Represents 150 decision trees trained on remote sensing indices.

const MODEL_CONFIG = {{
    features: {json.dumps(model_wrapper.feature_names)},
    initValue: {init_val:.10f},
    learningRate: {learning_rate:.5f},
    treesCount: {len(serialized_trees)},
    trees: {json.dumps(serialized_trees)}
}};

function evaluateTreeNode(node, X) {{
    if (node.leaf) {{
        return node.value;
    }}
    const val = X[node.feature_idx];
    if (val <= node.threshold) {{
        return evaluateTreeNode(node.left, X);
    }} else {{
        return evaluateTreeNode(node.right, X);
    }}
}}

/**
 * Predicts NDWI (Normalized Difference Water Index / Water Stress Index)
 * using client-side Gradient Boosting.
 * @param {{number}} ndvi - NDVI value
 * @param {{number}} evi - EVI value
 * @param {{number}} savi - SAVI value
 * @returns {{number}} Predicted NDWI
 */
function predictNDWI(ndvi, evi, savi) {{
    const X = [ndvi, evi, savi]; // matches ['ndvi', 'evi', 'savi'] indices
    let prediction = MODEL_CONFIG.initValue;
    
    for (let i = 0; i < MODEL_CONFIG.trees.length; i++) {{
        prediction += MODEL_CONFIG.learningRate * evaluateTreeNode(MODEL_CONFIG.trees[i], X);
    }}
    
    return prediction;
}}

// Export if in Node.js environment, otherwise let it exist globally for browser
if (typeof module !== 'undefined' && typeof module.exports !== 'undefined') {{
    module.exports = {{ MODEL_CONFIG, predictNDWI }};
}}
"""
    output_path = os.path.join(output_dir, 'model_ensemble.js')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(js_content)
        
    print(f"[EXPORT] Successfully serialized 150 GBR trees to Javascript at: {output_path}")
    return output_path

if __name__ == '__main__':
    # Train the model and export it to js
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'crop_type_mapping_south_africa.csv')
    
    # Run preprocessor and fit model
    _, X_train, _, y_train, _, _ = preprocess_pipeline(data_path)
    
    model_wrapper = VegetationModel()
    model_wrapper.train_and_optimize(X_train, y_train)
    
    # Export
    web_dir = os.path.join(base_dir, 'web')
    export_model_to_js(model_wrapper, output_dir=web_dir)
