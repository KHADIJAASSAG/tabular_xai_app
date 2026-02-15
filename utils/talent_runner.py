
import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add the root directory of the project to sys.path to ensure TALENT can be imported
current_dir = os.path.dirname(os.path.abspath(__file__)) # utils/
project_root = os.path.dirname(current_dir) # tabular_xai_app/
talent_root = os.path.join(project_root, "TALENT") 

if talent_root not in sys.path:
    sys.path.append(talent_root)

try:
    from TALENT.model.utils import (
        get_classical_args,
        get_deep_args,
        tune_hyper_parameters,
        get_method,
        set_seeds
    )
except ImportError as e:
    print(f"Warning: TALENT import failed: {e}. Functionality will be limited.")

def prepare_talent_data_from_csv(csv_path, target_col=None, task_type="classification"): # Auto-detect target if None?
    """
    Reads CSV, preprocesses it into the format expected by TALENT.
    Returns: train_val_data, test_data, info
    """
    df = pd.read_csv(csv_path)
    
    # Simple heuristic to find target if not provided (last column)
    if target_col is None:
        target_col = df.columns[-1]
    
    if target_col not in df.columns:
         raise ValueError(f"Target column {target_col} not found in CSV")

    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    # Identify feature types
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Split: Train (60%), Val (20%), Test (20%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42) # 0.25 * 0.8 = 0.2
    
    def get_dict_num(X_subset):
         # Extract numpy array for numeric columns
        if not num_cols:
             return None # TALENT expects None if empty? Or empty array?
        return {
            "train": X_train[num_cols].values if len(X_subset) > 0 else np.zeros((len(X_train), 0)),
            "val": X_val[num_cols].values if len(X_subset) > 0 else np.zeros((len(X_val), 0)),
            "test": X_test[num_cols].values if len(X_subset) > 0 else np.zeros((len(X_test), 0))
        }
    
    def get_dict_cat(X_subset):
         # Extract numpy array for categorical columns
        if not cat_cols:
             return None
        return {
            "train": X_train[cat_cols].astype(str).values if len(X_subset) > 0 else np.zeros((len(X_train), 0)),
            "val": X_val[cat_cols].astype(str).values if len(X_subset) > 0 else np.zeros((len(X_val), 0)),
            "test": X_test[cat_cols].astype(str).values if len(X_subset) > 0 else np.zeros((len(X_test), 0))
        }

    N = get_dict_num(X)
    C = get_dict_cat(X)
    
    y_dict = {
        "train": y_train.values,
        "val": y_val.values,
        "test": y_test.values
    }
    
    # Determine precise task type for TALENT
    num_classes = len(y.unique())
    if task_type.lower() == "regression" or (pd.api.types.is_numeric_dtype(y) and num_classes > 20):
        talent_task = "regression"
    elif num_classes == 2:
        talent_task = "binclass"
    else:
        talent_task = "multiclass"

    # Info dictionary
    info = {
        "task_type": talent_task, 
        "n_num_features": len(num_cols),
        "n_cat_features": len(cat_cols),
        "test_size": len(X_test),
        "train_size": len(X_train),
        "val_size": len(X_val)
    }
    
    # Reformulate N and C structure for return
    # TALENT expects: 
    # train_val_data = (N_trainval, C_trainval, y_trainval)
    
    def filter_split(d, splits):
        if d is None: return None
        return {k: v for k, v in d.items() if k in splits}

    train_val_data = (
        filter_split(N, ['train', 'val']),
        filter_split(C, ['train', 'val']),
        filter_split(y_dict, ['train', 'val'])
    )
    
    test_data = (
         filter_split(N, ['test']),
         filter_split(C, ['test']),
         filter_split(y_dict, ['test'])
    )

    return train_val_data, test_data, info


def run_talent_experiment(dataset_name, dataset_path, tune=False, model_type="mlp", target_col=None, max_epochs=50):
    results_list, time_list = [], []

    # Prepare data directly
    try:
        train_val_data, test_data, info = prepare_talent_data_from_csv(dataset_path, target_col=target_col)
    except Exception as e:
         return {"metric": "DataError", "mean_score": 0.0, "std_score": 0.0, "mean_time": 0.0, "error": str(e)}

    # Determine args type based on model
    deep_models = ['mlp', 'resnet', 'ftt', 'tabr', 'saint', 'tabtransformer', 'tabnet', 'amformer', 'trompt']
    
    try:
        if model_type in deep_models:
             args, default_para, opt_space = get_deep_args()
        else:
             args, default_para, opt_space = get_classical_args()
    except Exception as e:
         return {"metric": "ConfigError", "mean_score": 0.0, "std_score": 0.0, "mean_time": 0.0, "error": str(e)}

    # Override args
    args.dataset = dataset_name
    args.dataset_path = os.path.dirname(dataset_path) 
    args.tune = tune
    args.model_type = model_type 
    
    # FIX: get_deep_args loads opt_space based on default args (usually MLP), 
    # but we changed model_type. We need to reload opt_space if key is missing.
    if model_type not in opt_space:
        import json
        json_path = os.path.join(talent_root, "TALENT", "configs", "opt_space", f"{model_type}.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                opt_space = json.load(f)
        else:
             print(f"Warning: Could not find opt_space for {model_type} at {json_path}") 
    
    # Use max_epochs from parameter
    if hasattr(args, 'max_epoch'):
         args.max_epoch = max_epochs if not tune else args.max_epoch

    # Validation of cat_policy per model
    # Some models require 'indices' (transformers), others 'ohe' (mlp, resnet)
    transformers_models = ['ftt', 'saint', 'tabtransformer', 'tabr', 'trompt', 'amformer']
    if model_type in transformers_models:
        args.cat_policy = 'indices'
    else:
        # Default fallback, usually 'ohe' for MLP/ResNet
        args.cat_policy = 'ohe'

    if args.tune:
        args = tune_hyper_parameters(args, opt_space, train_val_data, info)

    metric_name = "Score" 
    
    for seed in range(args.seed_num):
        args.seed = seed
        set_seeds(seed)

        # Handle Method creation which might differ
        try:
             method_cls = get_method(args.model_type)
             method = method_cls(args, info["task_type"] == "regression")
        except Exception as e:
             return {"metric": f"MethodError-{model_type}", "mean_score": 0.0, "std_score": 0.0, "mean_time": 0.0, "error": str(e)}

        method.fit(train_val_data, info, train=True)
        time_cost = method.fit_time
        # predict returns vl, vres, metric_name, test_logit (4 values)
        _, vres, metric_name, _ = method.predict(
            test_data, info, model_name=args.evaluate_option
        )

        results_list.append(vres)
        time_list.append(time_cost)

    return {
        "metric": metric_name,
        "mean_score": float(np.mean(results_list)),
        "std_score": float(np.std(results_list)),
        "mean_time": float(np.mean(time_list)),
        "model_obj": method, # Return the last trained model object for XAI
        "info": info
    }
