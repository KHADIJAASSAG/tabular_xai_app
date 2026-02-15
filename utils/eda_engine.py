import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import io

def show_eda_page(df=None):
    """
    Function to display the EDA page within the Streamlit app.
    It takes a pandas DataFrame as input.
    """
    st.header("Exploratory Data Analysis (EDA)")
    
    if df is None:
        st.info("Please upload a dataset in the sidebar to view EDA.")
        return

    # 1. Dataset Overview
    st.subheader("1. Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    
    # Missing Values
    missing_data = df.isnull().sum()
    total_missing = missing_data.sum()
    col3.metric("Missing Values", total_missing)

    with st.expander("Show Raw Data"):
        st.dataframe(df.head())
    
    with st.expander("Data Types"):
        st.write(df.dtypes)
        
    with st.expander("Descriptive Statistics"):
        st.write(df.describe(include='all'))

    # 2. Target Variable Analysis
    st.subheader("2. Target Variable Analysis")
    target_col = st.selectbox("Select Target Variable for Analysis", df.columns, key="eda_target")
    
    if target_col:
        st.markdown(f"**Distribution of {target_col}**")
        fig, ax = plt.subplots()
        if pd.api.types.is_numeric_dtype(df[target_col]):
            sns.histplot(df[target_col], kde=True, ax=ax)
            st.pyplot(fig)
        else:
            sns.countplot(x=df[target_col], ax=ax)
            plt.xticks(rotation=45)
            st.pyplot(fig)

    # 3. Features Visualization
    st.subheader("3. Feature Visualization")
    
    # Identify numerical and categorical columns
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    viz_type = st.radio("Choose visualization type", ["Univariate (Single Variable)", "Bivariate (Variable vs Target)", "Correlation Matrix"])

    if viz_type == "Univariate (Single Variable)":
        selected_col = st.selectbox("Select Column", df.columns)
        if selected_col:
             fig, ax = plt.subplots()
             if selected_col in numeric_cols:
                 sns.histplot(df[selected_col], kde=True, ax=ax)
                 ax.set_title(f"Distribution of {selected_col}")
             else:
                 sns.countplot(y=df[selected_col], ax=ax, order=df[selected_col].value_counts().index)
                 ax.set_title(f"Count of {selected_col}")
             st.pyplot(fig)

    elif viz_type == "Bivariate (Variable vs Target)":
        if target_col:
            selected_col = st.selectbox("Select Feature to compare with Target", [c for c in df.columns if c != target_col])
            if selected_col:
                fig, ax = plt.subplots()
                
                # Numeric Feature vs Numeric Target (Scatter)
                if selected_col in numeric_cols and target_col in numeric_cols:
                    sns.scatterplot(data=df, x=selected_col, y=target_col, ax=ax)
                    ax.set_title(f"{selected_col} vs {target_col}")
                
                # Numeric Feature vs Categorical Target (Boxplot)
                elif selected_col in numeric_cols and target_col in categorical_cols:
                    sns.boxplot(data=df, x=target_col, y=selected_col, ax=ax)
                    ax.set_title(f"{selected_col} by {target_col}")

                # Categorical Feature vs Numeric Target (Boxplot)
                elif selected_col in categorical_cols and target_col in numeric_cols:
                    sns.boxplot(data=df, x=selected_col, y=target_col, ax=ax)
                    plt.xticks(rotation=45)
                    ax.set_title(f"{target_col} by {selected_col}")
                
                # Categorical vs Categorical (Countplot with hue)
                else:
                    sns.countplot(data=df, x=selected_col, hue=target_col, ax=ax)
                    plt.xticks(rotation=45)
                    ax.set_title(f"{selected_col} distribution by {target_col}")
                
                st.pyplot(fig)
        else:
            st.info("Please select a target variable first.")

    elif viz_type == "Correlation Matrix":
        if len(numeric_cols) > 1:
            st.write("Correlation Heatmap (Numerical columns only)")
            fig, ax = plt.subplots(figsize=(10, 8))
            corr = df[numeric_cols].corr()
            sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
            st.pyplot(fig)
        else:
            st.warning("Not enough numerical columns for correlation matrix.")
