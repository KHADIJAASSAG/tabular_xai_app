from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, r2_score, mean_squared_error, mean_absolute_error, make_scorer
from sklearn.model_selection import cross_validate
import numpy as np

def train_model(X_train, y_train, model_type="Random Forest", problem_type="Classification"):
    """
    Trains a model based on the selected type.
    """
    model = None
    
    if problem_type == "Classification":
        if model_type == "Random Forest":
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        elif model_type == "Logistic Regression":
            model = LogisticRegression(max_iter=1000)
        elif model_type == "Gradient Boosting":
            model = GradientBoostingClassifier(random_state=42)
            
    elif problem_type == "Regression":
         if model_type == "Random Forest":
            model = RandomForestRegressor(n_estimators=100, random_state=42)
         elif model_type == "Linear Regression":
            model = LinearRegression()
         elif model_type == "Gradient Boosting":
            model = GradientBoostingRegressor(random_state=42)
            
    if model:
        model.fit(X_train, y_train)
        
    return model

def cross_validate_model(model, X, y, problem_type, cv=5):
    """
    Performs cross-validation and returns metrics.
    """
    if problem_type == "Classification":
        scoring = {
            'accuracy': 'accuracy',
            'f1_weighted': 'f1_weighted',
            'precision_weighted': 'precision_weighted', 
            'recall_weighted': 'recall_weighted'
        }
    else:
        # Regression
        scoring = {
            'r2': 'r2',
            'neg_mean_squared_error': 'neg_mean_squared_error',
            'neg_mean_absolute_error': 'neg_mean_absolute_error'
        }
        
    scores = cross_validate(model, X, y, cv=cv, scoring=scoring)
    
    results = {}
    for metric, values in scores.items():
        if metric.startswith('test_'):
            metric_name = metric.replace('test_', '')
            if metric_name.startswith('neg_'):
                # Convert back to positive for MSE/MAE
                mean_val = -np.mean(values)
                metric_name = metric_name.replace('neg_', '')
            else:
                mean_val = np.mean(values)
                
            results[metric_name] = {
                'mean': round(mean_val, 4),
                'std': round(np.std(values), 4)
            }
            
    return results

def predict(model, X):
    """Returns predictions."""
    return model.predict(X)

def predict_proba(model, X):
    """Returns prediction probabilities (for classification)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    return None

def calculate_metrics(model, X_test, y_test, problem_type):
    """
    Calculates comprehensive metrics based on problem type.
    """
    y_pred = model.predict(X_test)
    metrics = {}
    
    if problem_type == "Classification":
        metrics["Accuracy"] = round(accuracy_score(y_test, y_pred), 4)
        # Handle binary vs multiclass automatically or assume binary for simplicity in this demo, 
        # but using 'weighted' average is safer for general cases
        metrics["Precision"] = round(precision_score(y_test, y_pred, average='weighted', zero_division=0), 4)
        metrics["Recall"] = round(recall_score(y_test, y_pred, average='weighted', zero_division=0), 4)
        metrics["F1 Score"] = round(f1_score(y_test, y_pred, average='weighted', zero_division=0), 4)
        
    elif problem_type == "Regression":
        metrics["R2 Score"] = round(r2_score(y_test, y_pred), 4)
        metrics["MSE"] = round(mean_squared_error(y_test, y_pred), 4)
        metrics["RMSE"] = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)
        metrics["MAE"] = round(mean_absolute_error(y_test, y_pred), 4)
        
    return metrics
