import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import os
from utils import data_manager, model_engine, xai_engine, llm_service, eda_engine
from utils.talent_runner import run_talent_experiment

# Configuration de la page
st.set_page_config(page_title="Tabular XAI with Conflict Resolution", layout="wide")

st.title("Explainable AI on Tabular Data")
st.markdown("### Upload Data, Train Models, and Resolve XAI Conflicts")

# Initialisation du Session State
if "df" not in st.session_state:
    st.session_state.df = None
if "model" not in st.session_state:
    st.session_state.model = None
if "X_train" not in st.session_state:
    st.session_state.X_train = None
if "X_test" not in st.session_state:
    st.session_state.X_test = None
if "feature_names" not in st.session_state:
    st.session_state.feature_names = None
if "talent_model_obj" not in st.session_state:
    st.session_state.talent_model_obj = None
if "talent_info" not in st.session_state:
    st.session_state.talent_info = None
if "temp_file_path" not in st.session_state:
    st.session_state.temp_file_path = None
if "all_results" not in st.session_state:
    st.session_state.all_results = []

# --- SIDEBAR: Data & Model ---
with st.sidebar:
    st.header("1. Data Upload")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Check if it's a new file to reset results
            if "last_file_name" not in st.session_state or st.session_state.last_file_name != uploaded_file.name:
                st.session_state.all_results = []
                st.session_state.last_file_name = uploaded_file.name

            # Sauvegarde temporaire pour TALENT
            temp_path = "temp_uploaded_data.csv"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            st.session_state.temp_file_path = temp_path
            
            df = data_manager.load_data(uploaded_file)
            st.session_state.df = df
            st.success("Data Loaded!")
        except Exception as e:
            st.error(f"Error loading data: {e}")
            
    if st.session_state.df is not None:
        st.header("2. Configuration")
        target_col = st.selectbox("Select Target Variable", st.session_state.df.columns)
        st.session_state.target_col = target_col
        
        problem_type = st.radio("Problem Type", ["Classification", "Regression"])
        model_options = ["Random Forest", "Logistic Regression", "Gradient Boosting", "Neural Network"]
        if problem_type == "Regression":
            model_options = ["Random Forest", "Linear Regression", "Gradient Boosting", "Neural Network"]
            
        model_type = st.selectbox("Select Model", model_options)
        
        if st.button("Train Model"):
            with st.spinner("Training..."):
                try:
                    # Data Splitting check
                    # We use standard 80/20 split from preprocess_data
                    X_train, X_test, y_train, y_test, features = data_manager.preprocess_data(st.session_state.df, target_col)
                    
                    st.info(f"**Data Split:** Training Set: {X_train.shape[0]} samples | Test Set: {X_test.shape[0]} samples")

                    # Cross-Validation Option
                    use_cv = st.checkbox("Perform 5-Fold Cross-Validation on Training Set", value=False)
                    
                    model = model_engine.train_model(X_train, y_train, model_type, problem_type)
                    
                    st.session_state.model = model
                    st.session_state.X_train = X_train
                    st.session_state.X_test = X_test
                    st.session_state.y_test = y_test
                    st.session_state.feature_names = features
                    st.session_state.problem_type = problem_type
                    
                    # Calculate metrics for the comparison table
                    test_metrics = model_engine.calculate_metrics(model, X_test, y_test, problem_type)
                    
                    result_entry = {
                        "Model": model_type,
                        "Category": "Standard (Sidebar)",
                        "Problem": problem_type
                    }
                    result_entry.update(test_metrics)
                    st.session_state.all_results.append(result_entry)

                    if use_cv:
                        with st.spinner("Running Cross-Validation..."):
                            cv_results = model_engine.cross_validate_model(model, X_train, y_train, problem_type, cv=5)
                            st.session_state.cv_results = cv_results
                            st.success("Training & Cross-Validation Complete!")
                    else:
                        st.session_state.cv_results = None
                        st.success("Training Complete!")
                        
                except Exception as e:
                    st.error(f"Training Failed: {e}")

# --- MAIN PAGE WITH TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Exploratory Data Analysis", 
    "🤖 Model Performance", 
    "🔍 Explainability", 
    "🚀 TALENT Benchmark",
    "📈 Model Comparison"
])

with tab1:
    if st.session_state.df is not None:
        eda_engine.show_eda_page(st.session_state.df)
    else:
        st.info("Please upload a dataset to view EDA.")

with tab2:
    if st.session_state.model is not None:
        st.subheader("Model Performance Metrics")
        
        # Calculate full metrics on TEST set
        test_metrics = model_engine.calculate_metrics(
            st.session_state.model, 
            st.session_state.X_test, 
            st.session_state.y_test, 
            st.session_state.problem_type
        )
        
        st.markdown("#### Test Set Evaluation")
        cols = st.columns(len(test_metrics))
        for i, (metric_name, metric_value) in enumerate(test_metrics.items()):
            cols[i].metric(label=metric_name, value=metric_value)
            
        # Display CV Results if available
        if hasattr(st.session_state, 'cv_results') and st.session_state.cv_results:
            st.divider()
            st.markdown("#### Cross-Validation (Training Set - 5 Folds)")
            cv_cols = st.columns(len(st.session_state.cv_results))
            for i, (metric_name, values) in enumerate(st.session_state.cv_results.items()):
                cv_cols[i].metric(
                    label=f"Mean {metric_name}", 
                    value=f"{values['mean']}",
                    delta=f"± {values['std']}"
                )
            
    else:
        st.info("Train a model to see performance metrics.")

with tab3:
    if st.session_state.model is not None or st.session_state.talent_model_obj is not None:
        st.subheader("Explain & Resolve")
        
        # Select which model to explain
        explain_options = []
        if st.session_state.model is not None: 
            explain_options.append("Standard Model")
        if st.session_state.talent_model_obj is not None: 
            explain_options.append("TALENT Model")
        
        if len(explain_options) == 0:
            st.warning("No trained model available. Please train a model first.")
        else:
            selected_explain_model = st.selectbox("Select Model to Explain", explain_options)
            
            row_idx = st.number_input("Select Instance Index to Explain", min_value=0, max_value=len(st.session_state.X_test)-1, value=0)
            
            if st.button("Generate Explanation"):
                instance = st.session_state.X_test.iloc[[row_idx]]
                
                # Select the actual model object
                if selected_explain_model == "Standard Model":
                    target_model = st.session_state.model
                else:
                    # Wrap TALENT model for XAI compatibility
                    target_model = xai_engine.TalentModelWrapper(
                        st.session_state.talent_model_obj, 
                        st.session_state.talent_info
                    )

                with st.spinner(f"Computing XAI for {selected_explain_model}..."):
                    try:
                        st.write(f"🔍 Analyzing instance {row_idx}...")
                        
                        # SHAP computation
                        with st.spinner("Computing SHAP values..."):
                            shap_vals, expected_val = xai_engine.compute_shap(target_model, st.session_state.X_train, instance, st.session_state.problem_type)
                        st.success("✅ SHAP values computed")
                        
                        # LIME computation
                        with st.spinner("Computing LIME explanation..."):
                            lime_exp = xai_engine.compute_lime(target_model, st.session_state.X_train, instance, st.session_state.feature_names, st.session_state.problem_type)
                        st.success("✅ LIME explanation generated")
                        
                        # Consistency analysis
                        consistency_score, comparison_df = xai_engine.calculate_consistency(shap_vals, lime_exp, st.session_state.feature_names)
                        narrative = llm_service.synthesize_explanation(shap_vals, lime_exp, consistency_score, comparison_df)
                        
                        st.divider()
                        st.markdown(f"### 📊 Consistency Analysis (Score: {consistency_score:.2f})")
                        st.info(f"**LLM Synthesis:** {narrative}")

                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("#### SHAP Feature Importance")
                            feature_names_list = st.session_state.X_train.columns.tolist()
                            
                            # Use raw values with bar_plot
                            shap.bar_plot(shap_vals, feature_names=feature_names_list, show=False)
                            st.pyplot(plt.gcf())
                            plt.clf()
                            
                        with col2:
                            st.markdown("#### LIME Local Explanation")
                            st.pyplot(lime_exp.as_pyplot_figure())
                        
                        # LIME Details Table
                        st.divider()
                        st.markdown("#### 📝 LIME Detailed Conditions")
                        lime_list = lime_exp.as_list()
                        lime_details_df = pd.DataFrame(lime_list, columns=['Feature Condition', 'Weight (Impact)'])
                        st.dataframe(lime_details_df, use_container_width=True)
                        
                    except Exception as e:
                        import traceback
                        st.error(f"❌ XAI Error: {e}")
                        with st.expander("🔍 Full Error Traceback"):
                            st.code(traceback.format_exc())
    else:
        st.info("Train a model first to generate explanations.")


with tab4:
    st.subheader("TALENT Benchmark (Multi-Seed Evaluation)")
    st.write("Evaluate model robustness across different random seeds using Deep Learning methods from the TALENT library.")
    
    model_category = st.radio("Select Model Category", ["Black Box (High Performance)", "Glass Box (Interpretable)"])
    
    if model_category == "Black Box (High Performance)":
        talent_model_options = ["mlp", "resnet", "ftt", "tabr", "saint", "xgboost", "catboost", "RandomForest", "tabtransformer", "tabnet"]
    else:
        # Glass Box models filtering based on problem type
        # problem_type is defined in the sidebar configuration
        if 'problem_type' in locals():
            current_problem = problem_type
        elif 'problem_type' in st.session_state:
            current_problem = st.session_state.problem_type
        else:
            current_problem = "Classification" # Default
            
        if current_problem == "Classification":
             # LinearRegression is for Regression
             talent_model_options = ["LogReg", "NaiveBayes", "knn"]
        else:
             # LogReg, NaiveBayes are for Classification
             talent_model_options = ["LinearRegression", "knn"]

    talent_model_type = st.selectbox(
        "Select Model", 
        talent_model_options,
        index=0
    )
    
    tune_opt = st.checkbox("Enable Hyperparameter Tuning (Takes longer)", value=False)
    
    # Let user control epochs for better performance
    max_epochs = st.slider("Max Epochs (more epochs = better results, but slower)", min_value=5, max_value=200, value=50, step=5)
    
    if st.button("Run TALENT Benchmark"):
        if st.session_state.temp_file_path:
            with st.spinner(f"Running TALENT experiments with {talent_model_type}... This may take a while (GPU recommended)."):
                try:
                    # On utilise le fichier temporaire sauvegardé lors de l'upload
                    # Note: We need the return to include the model object if we want to explain it
                    # Original run_talent_experiment returns a dict of metrics.
                    # We need a modified version or a way to get the last trained method.
                    from utils.talent_runner import prepare_talent_data_from_csv, get_method, get_deep_args, get_classical_args, set_seeds
                    
                    # We'll rerun the core part here or modify talent_runner to return the model.
                    # For now, let's keep it simple and store it in session state if possible.
                    
                    talent_results = run_talent_experiment(
                        dataset_name="custom_user_data",
                        dataset_path=st.session_state.temp_file_path,
                        tune=tune_opt,
                        model_type=talent_model_type,
                        target_col=st.session_state.target_col if 'target_col' in st.session_state else None,
                        max_epochs=max_epochs
                    )

                    # HACK: To support XAI, we need the actual model object. 
                    # Let's modify run_talent_experiment to return it or reconstruct it here.
                    # Since we want to be fast, I will modify talent_runner to return the last method object.
                    
                    # Better target inference: use the one selected in sidebar if available
                    target_variable = None
                    # We can't easily access the sidebar variable here without session state.
                    # But the user must have selected it to train the main model? 
                    # Actually, let's just use the last column default or ask user?
                    # Ideally, store target_col in session_state when training in sidebar.
                    
                    if "error" in talent_results:
                         st.error(f"TALENT Error: {talent_results['error']}")
                    else:
                        st.success("TALENT Evaluation Completed")
                        st.session_state.talent_model_obj = talent_results['model_obj']
                        st.session_state.talent_info = talent_results['info']
                        
                        c1, c2 = st.columns(2)
                        c1.metric(
                            label=f"Mean {talent_results['metric']}",
                            value=f"{talent_results['mean_score']:.4f}",
                            delta=f"± {talent_results['std_score']:.4f}"
                        )
                        c2.metric(label="Avg Training Time", value=f"{talent_results['mean_time']:.2f} s")
                        
                        # Add to comparison results
                        talent_entry = {
                            "Model": talent_model_type,
                            "Category": model_category,
                            "Problem": st.session_state.problem_type if 'problem_type' in st.session_state else "Unknown"
                        }
                        # TALENT results might have specific metric name, we try to map it
                        m_name = talent_results['metric']
                        talent_entry[m_name] = round(talent_results['mean_score'], 4)
                        talent_entry["Time (s)"] = round(talent_results['mean_time'], 2)
                        st.session_state.all_results.append(talent_entry)

                except Exception as e:
                    import traceback
                    st.error(f"TALENT failed: {e}\n\nTraceback:\n{traceback.format_exc()}")
        else:
            st.warning("Please upload a file first.")

with tab5:
    st.subheader("📊 Comparative Performance Table")
    if st.session_state.all_results:
        comparison_df = pd.DataFrame(st.session_state.all_results)
        
        # Reorder columns to have Model and Category first
        cols = comparison_df.columns.tolist()
        if "Model" in cols: cols.insert(0, cols.pop(cols.index("Model")))
        if "Category" in cols: cols.insert(1, cols.pop(cols.index("Category")))
        comparison_df = comparison_df[cols]
        
        st.dataframe(comparison_df.style.highlight_max(axis=0, subset=comparison_df.columns[2:]), use_container_width=True)
        
        # Download button for results
        csv = comparison_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name='model_comparison_results.csv',
            mime='text/csv',
        )
    else:
        st.info("Train some models or run the TALENT benchmark to see comparisons here.")
