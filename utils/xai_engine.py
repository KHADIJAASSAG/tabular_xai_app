import shap
import lime
import lime.lime_tabular
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

class TalentModelWrapper:
    """
    Wraps a TALENT model to provide a standard scikit-learn like interface
    (predict and predict_proba) for XAI tools like SHAP and LIME.
    """
    def __init__(self, model, info, device="cpu"):
        self.model = model
        self.info = info
        self.device = device
        self.task_type = info.get("task_type", "multiclass")

    def _prepare_data(self, X):
        # TALENT expects a tuple (N, C, y) or similar via data_loader_process
        # For XAI, we usually get a numpy array or DataFrame.
        # We need to recreate the N (numerical) and C (categorical) structure.
        if isinstance(X, pd.DataFrame):
            X_df = X
        else:
            # Assume it's a numpy array, we need column info to split N/C
            # For simplicity, we assume the X matches the training structure
            # but SHAP/LIME usually pass numpy arrays.
            # We'll use the counts from info.
            # This logic is simplified; in a production app, we'd store feature names/types better.
            X_df = pd.DataFrame(X)

        num_feats = self.info.get("n_num_features", 0)
        N = X_df.iloc[:, :num_feats].values if num_feats > 0 else None
        C = X_df.iloc[:, num_feats:].values if self.info.get("n_cat_features", 0) > 0 else None
        
        # Wrap in dicts for TALENT Dataset/Method
        N_dict = {"test": N} if N is not None else None
        C_dict = {"test": C} if C is not None else None
        y_dict = {"test": np.zeros(len(X_df))} # Dummy labels
        
        return (N_dict, C_dict, y_dict)

    def predict(self, X):
        self.model.model.eval()
        data = self._prepare_data(X)
        # predict returns (loss, res, metric_name, logits/preds)
        _, _, _, output = self.model.predict(data, self.info, model_name="epoch-last")
        
        if self.task_type == "regression":
            return output.flatten()
        else:
            # Return class labels
            return np.argmax(output, axis=1)

    def predict_proba(self, X):
        self.model.model.eval()
        data = self._prepare_data(X)
        _, _, _, logits = self.model.predict(data, self.info, model_name="epoch-last")
        
        # Convert logits to probabilities
        from torch.nn.functional import softmax
        import torch
        probs = softmax(torch.tensor(logits), dim=1).numpy()
        return probs

def compute_shap(model, X_train, X_instance, task_type="Classification"):
    """
    Computes SHAP values.
    Uses KernelExplainer as a generic fallback.
    Returns a 1D numpy array of SHAP values and the expected value.
    """
    # Background data
    background = shap.kmeans(X_train, 10) if len(X_train) > 100 else X_train
    
    predict_fn = model.predict_proba if hasattr(model, 'predict_proba') else model.predict
    
    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(X_instance)
    
    # Extract values for the instance and ensure 1D array
    if task_type == "Classification":
        if isinstance(shap_values, list):
            # Binary or multiclass - usually we want the positive class (index 1 for binary)
            if len(shap_values) == 2:
                # Binary: shap_values is [class_0_vals, class_1_vals]
                # Each is shape (n_instances, n_features)
                # We want class 1 (positive class) for instance 0
                vals = shap_values[1][0]  # Shape: (n_features,)
                exp_val = explainer.expected_value[1]
            else:
                # Multiclass: use class 0 or the predicted class
                vals = shap_values[0][0]
                exp_val = explainer.expected_value[0]
        else:
            # Single class or regression-like output
            vals = shap_values[0]
            exp_val = explainer.expected_value
    else:
        # Regression
        vals = shap_values[0] if len(shap_values.shape) > 1 else shap_values
        exp_val = explainer.expected_value
    
    # Ensure 1D: if vals is still multi-dimensional, flatten
    vals = np.array(vals).flatten()
    
    # Final validation: vals should be 1D with length = n_features
    if vals.ndim != 1:
        raise ValueError(f"SHAP values should be 1D, got shape {vals.shape}")
    
    return vals, exp_val

def compute_lime(model, X_train, X_instance, feature_names, task_type="Classification", class_names=None):
    """
    Computes LIME explanation.
    """
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=np.array(X_train),
        feature_names=feature_names,
        class_names=class_names,
        mode="classification" if task_type == "Classification" else "regression"
    )
    
    predict_fn = model.predict_proba if hasattr(model, 'predict_proba') else model.predict
    
    instance_array = np.array(X_instance).flatten()
    exp = explainer.explain_instance(
        data_row=instance_array,
        predict_fn=predict_fn
    )
    return exp

def calculate_consistency(shap_vals, lime_exp, feature_names):
    """
    Calculates consistency between SHAP and LIME.
    Returns: Consistency Score (-1 to 1), Rank DataFrame
    """
    # Process SHAP to get feature importance mapping
    # shap_vals is usually np.array. If it's a list (classification), we handled that above.
    
    # Handle SHAP
    if isinstance(shap_vals, np.ndarray):
         # Flatten if single instance
         shap_vals = shap_vals.flatten()
    
    shap_dict = dict(zip(feature_names, shap_vals))
    
    # Process LIME
    # LIME exp.as_list() returns [(feature_name_condition, weight), ...]
    # We need to map back to original feature names.
    # LIME modifies names (e.g. "age > 20"). We need a robust way or just use the local importance map if available.
    # exp.local_exp[1] gives list of (index, weight). Index matches X_train columns.
    
    # Getting LIME local importance by index
    # local_exp is a dict {label: [(index, weight), ...]}
    # We use label 1 for binary classification usually.
    # If regression, key is likely dummy.
    
    lime_weights_map = {}
    
    # Attempt to retrieve local_exp
    try:
        # Get the first available key (class)
        available_keys = list(lime_exp.local_exp.keys())
        # Ideally we want the positive class.
        target_key = available_keys[-1] # Usually 1 in binary [0, 1]
        
        lime_list = lime_exp.local_exp[target_key]
        for idx, weight in lime_list:
            fname = feature_names[idx]
            lime_weights_map[fname] = weight
            
    except Exception as e:
        print(f"Error parsing LIME: {e}")
        return 0.0, pd.DataFrame()

    # Create comparison dataframe
    features = feature_names
    shap_ranks = []
    lime_ranks = []
    
    data = []
    
    for f in features:
        s_val = shap_dict.get(f, 0)
        l_val = lime_weights_map.get(f, 0)
        data.append({
            "Feature": f,
            "SHAP_Val": s_val,
            "LIME_Val": l_val,
            "SHAP_Abs": abs(s_val),
            "LIME_Abs": abs(l_val)
        })
        
    df_comp = pd.DataFrame(data)
    
    # Rank by Absolute Importance (Descending)
    df_comp["SHAP_Rank"] = df_comp["SHAP_Abs"].rank(ascending=False)
    df_comp["LIME_Rank"] = df_comp["LIME_Abs"].rank(ascending=False)
    
    # Calculate Correlation
    if len(df_comp) > 1:
        corr, _ = spearmanr(df_comp["SHAP_Rank"], df_comp["LIME_Rank"])
    else:
        corr = 1.0
        
    return corr, df_comp
