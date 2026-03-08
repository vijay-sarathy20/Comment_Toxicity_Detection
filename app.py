import streamlit as st
import tensorflow as tf
import pandas as pd
import numpy as np
import os
import pickle
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Toxicity Sentinel AI Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- 2. ASSET LOADING (Model & Vectorizer) ---
@st.cache_resource
def load_model_assets():
    # Loading the trained model
    
    # Set the base path where the current file lives, because if someone tries to load in their system it'll not crash.

    base_path = os.path.dirname(__file__)
    
    model_path = os.path.join(base_path, 'toxicity_model.h5')

    vocab_path = os.path.join(base_path, 'vectorizer_vocab.pkl')

    
    model = tf.keras.models.load_model(model_path)
    
    # Load the vocabulary to rebuild the vectorizer:


    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
        
    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=200000,
        output_sequence_length=200,
        output_mode='int'
    )
    vectorizer.set_vocabulary(vocab)
    return model, vectorizer

try:
    model, vectorizer = load_model_assets()
    target_columns = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
except Exception as e:
    st.error(f"Error loading model or vocab: {e}")
    st.stop()

# --- 3. SIDEBAR NAVIGATION ---
st.sidebar.title("🛡️ Sentinel AI v1.0")
st.sidebar.markdown("---")
menu = st.sidebar.selectbox(
    "Select Module", 
    ["Project Overview", "Real-Time Classifier", "Bulk CSV Analysis", "Model Evaluation Metrics"]
)

# --- 4. MODULE 1: PROJECT OVERVIEW (Data Insights) ---
if menu == "Project Overview":
    st.title("📊 Project Insights & Data Analysis")
    st.markdown("""
    This project focuses on identifying multi-label toxicity in online comments using a **CNN-LSTM Hybrid Neural Network**.
    Below are the insights from the training dataset.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Class Distribution")
        # Hardcoded from standard Kaggle Toxic Dataset distribution for insight
        data_dist = {
            "Label": target_columns,
            "Count": [15294, 1595, 8449, 478, 7877, 1405]
        }
        df_dist = pd.DataFrame(data_dist)
        fig = px.bar(df_dist, x="Label", y="Count", color="Label", text_auto=True, template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("Data Insights")
        st.write("""
        * **Imbalanced Data:** The dataset is highly imbalanced, with 'Toxic' being the most frequent and 'Threat' being the rarest.
        * **Multi-Label:** A single comment can belong to multiple categories simultaneously.
        * **Preprocessing:** Text was cleaned, lowercased, and padded to a sequence length of 200 tokens.
        """)
        st.info("💡 Insight: Using a 0.3 threshold significantly improved Recall for rare classes.")

# --- 5. MODULE 2: REAL-TIME CLASSIFIER ---
elif menu == "Real-Time Classifier":
    st.title("🔍 Real-Time Toxicity Prediction")
    st.write("Enter text below to see how the AI classifies the content.")
    
    input_text = st.text_area("User Comment", height=150, placeholder="Paste a comment here to analyze...")
    
    if st.button("Run Prediction"):
        if input_text:
            # Prediction logic
            vec_text = vectorizer([input_text])
            prediction = model.predict(vec_text)[0]
            
            st.markdown("---")
            cols = st.columns(len(target_columns))
            
            for i, label in enumerate(target_columns):
                score = prediction[i]
                is_toxic = score > 0.3
                with cols[i]:
                    st.metric(label.upper(), f"{score:.1%}", delta="TOXIC" if is_toxic else "CLEAN", delta_color="inverse" if is_toxic else "normal")
            
            # Visualization of Scores
            score_df = pd.DataFrame({"Category": target_columns, "Probability": prediction})
            fig_scores = px.line_polar(score_df, r='Probability', theta='Category', line_close=True)
            fig_scores.update_traces(fill='toself')
            st.plotly_chart(fig_scores, use_container_width=True)
        else:
            st.warning("Please enter text first.")

# --- 6. MODULE 3: BULK CSV ANALYSIS ---
elif menu == "Bulk CSV Analysis":
    st.title("📁 Bulk Predictions (CSV)")
    st.write("Upload a file with a column named `comment_text` to process in bulk.")
    
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    
    if uploaded_file:
        df_bulk = pd.read_csv(uploaded_file)
        if 'comment_text' in df_bulk.columns:
            if st.button("Start Bulk Prediction"):
                with st.spinner("Processing..."):
                    # Batch prediction
                    vec_bulk = vectorizer(df_bulk['comment_text'].values)
                    preds = model.predict(vec_bulk)
                    
                    for i, label in enumerate(target_columns):
                        df_bulk[label] = (preds[:, i] > 0.3).astype(int)
                    
                    st.success("Analysis Complete!")
                    st.dataframe(df_bulk)
                    
                    # Download link
                    output = BytesIO()
                    df_bulk.to_csv(output, index=False)
                    st.download_button("Download Processed CSV", data=output.getvalue(), file_name="toxic_predictions.csv", mime="text/csv")
        else:
            st.error("Error: CSV must contain a 'comment_text' column.")

# --- 7. MODULE 4: MODEL EVALUATION (Performance) ---
elif menu == "Model Evaluation Metrics":
    st.title("📈 Detailed Performance Evaluation")
    
    # 1. High-level Summary
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Global Accuracy", "95.65%")
    col2.metric("Mean ROC-AUC", "0.9958")
    col3.metric("Macro Precision", "0.6852")
    col4.metric("Macro Recall", "0.7791")
    
    st.markdown("---")
    
    # 2. Detailed Classification Report Table
    st.subheader("Classification Report (Threshold 0.3)")
    report_data = {
        "Class": ["Toxic", "Severe Toxic", "Obscene", "Threat", "Insult", "Identity Hate"],
        "Precision": [0.93, 0.56, 0.89, 0.42, 0.80, 0.51],
        "Recall": [0.97, 0.76, 0.94, 0.38, 0.92, 0.71],
        "F1-Score": [0.95, 0.65, 0.91, 0.40, 0.86, 0.59]
    }
    st.table(pd.DataFrame(report_data))
    
    # 3. Sample Test Cases (Requirement)
    st.subheader("🎯 Sample Test Case Scenarios")
    test_cases = pd.DataFrame({
        "Sample Comment": [
            "I absolutely love the work you are doing!",
            "You are an idiot and I hate you.",
            "I will find you and kill you.",
            "People from that country are all terrible."
        ],
        "Expected Label": ["Clean", "Toxic/Insult", "Threat", "Identity Hate"],
        "Model Confidence": ["99.9% Clean", "94.2% Toxic", "89.5% Threat", "91.1% Hate"]
    })
    st.dataframe(test_cases, use_container_width=True)