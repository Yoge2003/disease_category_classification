# GUVI Project Evaluation Guide & Presentation Support

## 1. Project Explanation
This project develops an intelligent medical classification system. Using a dataset of over 60,000 clinical trials, we built an NLP-based machine learning pipeline that categorizes trial summaries into 8 major disease areas with ~95% accuracy.

## 2. Problem Statement
The healthcare industry has vast amounts of unstructured text. Manually reviewing and indexing thousands of clinical trials is slow and prone to error. This project automates that process, allowing researchers to instantly categorize and search through medical studies.

## 3. Dataset Detail
- **Source**: ClinicalTrials.gov
- **Size**: 60,337 records
- **Target Variable**: `source_condition_query` (8 categories)
- **Primary Feature**: `brief_summary` (Medical abstract)

## 4. NLP Pipeline Explanation
Our pipeline includes:
1. **Cleaning**: URL, HTML, and punctuation removal.
2. **Normalization**: Case folding and number removal.
3. **Tokenization**: Breaking text into words.
4. **Lemmatization**: Reducing words to their root form (e.g., "Mastectomies" -> "Mastectomy").
5. **Stopword Removal**: Removing noise words like "the", "a", "is".

## 5. TF-IDF Explanation
TF-IDF (Term Frequency-Inverse Document Frequency) measures how important a word is to a document relative to all other documents. It penalizes words like "patient" that appear everywhere and boosts words like "glaucoma" that are unique to specific categories.

## 6. Modeling & Selection
We compared **Naive Bayes, Logistic Regression, Random Forest, and Linear SVC**.
- **Naive Bayes**: Fast, 90% accuracy.
- **Linear SVC**: Best performer at 94.6% accuracy. 
Linear SVC was selected because it handles high-dimensional, sparse text vectors exceptionally well.

## 7. Streamlit Dashboard
The app provides:
- **Home**: Project context.
- **EDA**: Visual insights into disease trends.
- **Model**: Real-time accuracy metrics.
- **Prediction**: Interactive sandbox to test the model with new text.

## 🎯 Viva Q&A Support

**Q: Why use Lemmatization instead of Stemming?**
*A: Medical terms are precisely defined. Lemmatization ensures we get the actual linguistic root, whereas stemming might chop off critical medical suffixes.*

**Q: What is Class Imbalance?**
*A: It's when one category has significantly more data than others (e.g., Breast Cancer vs. Sickle Cell). We used stratified splitting to ensure the model learns from all groups fairly.*

**Q: Why Linear SVC for text?**
*A: Text data is high-dimensional. SVC with a linear kernel is highly effective at finding the hyperplane that separates these categories in vector space.*
