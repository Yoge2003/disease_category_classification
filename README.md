# Clinical Trial Disease Category Classification

## 🏥 Project Overview
An end-to-end Machine Learning and Natural Language Processing (NLP) pipeline designed to classify clinical trial summaries into eight major disease categories. This project is part of the GUVI/HCL Data Science Mini Project series.

## 🚀 Key Features
- **NLP Preprocessing**: Custom pipeline for medical text normalization (Stopwords, Lemmatization, Regex).
- **Feature Engineering**: TF-IDF Vectorization with Unigrams and Bigrams.
- **Model Comparison**: Multinomial NB, Logistic Regression, Random Forest, and Linear SVC.
- **Interactive Dashboard**: Full Streamlit application for EDA and real-time predictions.
- **Modular Architecture**: Clean, production-ready code structure.

## 📂 Directory Structure
```text
clinical_trial_disease_classification/
├── data/               # Raw and Processed datasets
├── src/                # Modular source code
├── models/             # Trained .pkl files
├── reports/            # Metrics and visualizations
├── app.py              # Streamlit Application
├── main.py             # Pipeline Orchestrator
└── README.md           # Project Documentation
```

## 🛠️ Technologies Used
- **Python 3.11**
- **Pandas & NumPy** (Data processing)
- **Scikit-Learn** (Modeling)
- **NLTK** (NLP)
- **Streamlit** (UI)
- **Plotly & Seaborn** (Visualization)

## 🚦 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Pipeline
This script cleans the data, trains the models, and saves the best performer.
```bash
python main.py
```

### 3. Launch the Application
```bash
streamlit run app.py
```

## 📊 Result Summary
The **Linear SVC** model emerged as the best performer with an **Accuracy of ~94%**, effectively handling medical jargon and high-vocabulary sparsity.

---
**Author**: GUVI Student Portfolio
**Date**: June 2026
