import streamlit as st
import pandas as pd
import joblib
import os
from src import config, visualization, predict, data_loader

# Page Configuration
st.set_page_config(
    page_title="Clinical Trial Disease Predictor",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #636EFA;
        color: white;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #ffffff;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        border: 1px solid #e0e0e0;
    }
    .disease-title {
        color: #636EFA;
        font-size: 24px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Home", 
    "📊 Dataset Overview", 
    "📈 EDA Dashboard", 
    "🤖 Model Performance", 
    "🎯 Disease Prediction"
])

def load_processed_data():
    if os.path.exists(config.PROCESSED_DATA_PATH):
        return pd.read_csv(config.PROCESSED_DATA_PATH)
    return None

# --- Page: Home ---
if page == "🏠 Home":
    st.title("🏥 Clinical Trial Disease Category Classification")
    st.subheader("NLP & Machine Learning Based Diagnostic System")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### Project Overview
        This project utilizes Natural Language Processing (NLP) to classify clinical trial summaries into specific disease categories. 
        By analyzing the `Brief Summary` of clinical trials, the system can automatically identify the therapeutic area, 
        supporting medical researchers and healthcare analytics.
        
        ### Key Objectives
        *   **Automated Classification**: Categorize trials into 8 major disease areas.
        *   **Scalable NLP**: Pipeline for cleaning and vectorizing clinical text.
        *   **High Precision**: Utilizing Linear Support Vector Machines for optimal accuracy.
        
        ### Disease Categories Covered
        *   Breast Cancer, COVID-19, Type 2 Diabetes, Anxiety,
        *   COPD, Rheumatoid Arthritis, Glaucoma, Sickle Cell Anemia.
        """)
        
    with col2:
        st.info("**Technologies Used**")
        st.write("- Python, Pandas, Scikit-Learn")
        st.write("- NLTK (Tokenization, Lemmatization)")
        st.write("- TF-IDF Vectorization")
        st.write("- Streamlit Dashboard")

# --- Page: Dataset Overview ---
elif page == "📊 Dataset Overview":
    st.title("📊 Dataset Deep Dive")
    df = load_processed_data()
    
    if df is not None:
        st.write(f"Total Records: **{len(df)}** | Total Columns: **{len(df.columns)}**")
        
        st.write("### Data Preview")
        st.dataframe(df.head(10))
        
        st.write("### Column Details")
        st.json({
            "Target": config.TARGET_COL,
            "Feature": config.FEATURE_COL,
            "Metadata": ["overall_status", "study_type", "sex", "phase", "healthy_volunteers"]
        })
    else:
        st.error("Processed data not found. Please run the training pipeline first.")

# --- Page: EDA Dashboard ---
elif page == "📈 EDA Dashboard":
    st.title("📈 Exploratory Data Analysis")
    df = load_processed_data()
    
    if df is not None:
        tab1, tab2, tab3 = st.tabs(["Distribution", "Text Analysis", "Keywords"])
        
        with tab1:
            st.write("### Disease Category Distribution")
            st.pyplot(visualization.plot_category_distribution(df))
            st.caption("Insight: Breast Cancer and Diabetes are the most represented classes.")
            
        with tab2:
            st.write("### Summary Text Length Analysis")
            st.plotly_chart(visualization.plot_summary_length_dist(df))
            st.caption("Insight: Most summaries are between 400-800 characters.")
            
        with tab3:
            st.write("### Medical Terminology WordCloud")
            selected_cat = st.selectbox("Select Category", df[config.TARGET_COL].unique())
            cat_text = df[df[config.TARGET_COL] == selected_cat]['cleaned_summary']
            st.pyplot(visualization.plot_wordcloud(cat_text, f"Top Terms in {selected_cat}"))
    else:
        st.error("Processed data not found.")

# --- Page: Model Performance ---
elif page == "🤖 Model Performance":
    st.title("🤖 Model Evaluation Metrics")
    
    if os.path.exists(os.path.join(config.REPORTS_DIR, "model_report.md")):
        with open(os.path.join(config.REPORTS_DIR, "model_report.md"), "r") as f:
            st.markdown(f.read())
            
        st.write("### Confusion Matrix")
        cm_path = os.path.join(config.FIGURES_DIR, "confusion_matrix_linear_svc.png")
        if os.path.exists(cm_path):
            st.image(cm_path)
    else:
        st.warning("Model report not found. Complete training to see metrics.")

# --- Page: Disease Prediction ---
elif page == "🎯 Disease Prediction":
    st.title("🎯 Disease Category Prediction")
    st.write("Enter a Clinical Trial brief summary below to predict its disease category.")
    
    user_input = st.text_area("Trial Brief Summary", height=200, placeholder="Enter text here...")
    
    if st.button("Predict Category"):
        if user_input.strip() == "":
            st.warning("Please enter some text.")
        else:
            try:
                predictor = predict.DiseasePredictor()
                result = predictor.predict(user_input)
                probs = predictor.predict_proba(user_input)
                
                st.markdown(f"""
                <div class="prediction-box">
                    <p>Suggested Disease Category:</p>
                    <p class="disease-title">{result}</p>
                </div>
                """, unsafe_allow_html=True)
                
                if probs:
                    st.write("### Confidences")
                    prob_df = pd.DataFrame(probs, columns=["Category", "Probability"])
                    st.bar_chart(prob_df.set_index("Category"))
                    
            except Exception as e:
                st.error(f"Error loading model: {e}")
                st.info("Ensure you have run `main.py` successfully.")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("GUVI Data Science Mini Project | HCL Excellence Series")
