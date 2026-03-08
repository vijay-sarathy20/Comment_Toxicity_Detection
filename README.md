# 🛡️ Comment Toxicity Detection 

## 📌 Project Overview
In the digital age, manual moderation of millions of online comments is impossible. However, simple keyword filters fail to understand context, sarcasm, or nuances in human aggression. This project implements a **Multi-Label Deep Learning System** designed to analyze 150,000+ comments and categorize them into 6 distinct toxicity "signatures."

By utilizing a **CNN-LSTM Hybrid Architecture**, this system doesn't just look for bad words; it understands the structural "DNA" of toxic behavior to ensure safer online communities.


## 📥 Required Assets (Action Required)
Due to GitHub's file size limitations (100MB limit), the trained weights have been hosted externally. To run the application, you must download the model file and place them in the project root directory.

* **Trained Model:** [Download toxicity_model.h5 (300MB)](https://drive.google.com/file/d/137d9HnVBnmXVr-lXHNJOPSWxtSudLz7F/view?usp=drive_link)

---

## 🧬 The Linguistic Dimensions (The Data)
Unlike binary classifiers, our model predicts 6 independent dimensions of toxicity simultaneously:
* **Toxic:** General rude or disrespectful behavior.
* **Severe Toxic:** Extremely aggressive or harmful language.
* **Obscene:** Content containing vulgarity or offensive sexual language.
* **Threat:** Explicit statements of intent to harm or kill.
* **Insult:** Language targeted at demeaning an individual.
* **Identity Hate:** Targeted aggression against race, religion, or sexual orientation.

---

## 🤖 The Deep Learning Pipeline

### 1. Natural Language Preprocessing (NLP)
Raw text is messy. We utilized a **Text Vectorization** layer to:
* **Tokenize:** Break sentences into individual words.
* **Standardize:** Lowercase text and remove punctuation.
* **Vectorize:** Convert words into numerical integer sequences.
* **Padding:** Ensure every input is exactly 200 tokens long to maintain consistent Neural Network input shapes.

### 2. Hybrid Model Architecture (CNN + LSTM)
Engineered a custom **Keras Sequential Model** that combines two powerful architectures:
* **1D Convolutional Layers (CNN):** Excellent at detecting local patterns (e.g., specific toxic phrases or "trigger" words).
* **Bidirectional LSTM Layers:** Captures the "Sequential Context." It reads the sentence forward and backward to understand if a word's meaning changes based on the words surrounding it.
* **Sigmoid Activation:** Since a comment can be both "Obscene" and "Insult" at the same time, we used Sigmoid (not Softmax) to allow for independent multi-label probabilities.

### 3. Optimization Strategy
* **Binary Cross-Entropy Loss:** Calculated for each of the 6 labels.
* **Safety-First Threshold (0.3):** We lowered the classification threshold from 0.5 to 0.3. This prioritizes **Recall**, ensuring the model catches 90%+ of dangerous threats, even if it's slightly more "sensitive."

---

## 📊 Model Performance Metrics
The model achieved world-class results on the validation dataset:

| Metric | Result | Interpretation |
| :--- | :--- | :--- |
| **ROC-AUC** | **0.9958** | Near-perfect ability to distinguish between toxic and clean classes. |
| **Accuracy** | **95.65%** | High precision across all predicted comment categories. |
| **Toxic Recall** | **97.0%** | Successfully identified almost every toxic comment in the test set. |



---

## 💻 Sentinel AI Dashboard (Streamlit)
The project includes a professional-grade web interface for real-world deployment:
* **Real-Time Analysis:** Enter text to see an instant probability breakdown.
* **Radar (Spider) Visualization:** Visually maps the comment's "Toxicity Signature."
* **Bulk CSV Processor:** Upload thousands of comments for rapid, automated moderation.
* **Insights Module:** Interactive bar charts showing training data distribution and model evaluation metrics.

---

## 🚀 How to Run Locally
1. Clone the repository.
2. Install dependencies:  
   `pip install -r requirements.txt`
3. Launch the dashboard:  
   `streamlit run app.py`

---

## 🎓 Conclusion
This project demonstrates the power of combining **Convolutional Neural Networks** with **Long Short-Term Memory** units for NLP tasks. By automating the detection of hate speech and threats with a 99% ROC-AUC score, we provide a scalable solution for maintaining civil discourse on modern digital platforms.

**Developed by: Vijay Sarathy K S**