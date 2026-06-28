import os

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data paths
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "clinical_trials.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_clinical_trials.csv")

# Model paths
MODELS_DIR = os.path.join(BASE_DIR, "models")
VECTORIZER_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")

# Metrics & Reports
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")

# Column names
TARGET_COL = "source_condition_query"
FEATURE_COL = "brief_summary"

# Random state for reproducibility
RANDOM_STATE = 42

# Preprocessing configs
MAX_FEATURES = 10000
NGRAM_RANGE = (1, 2)
TEST_SIZE = 0.2
