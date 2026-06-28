import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from . import config

def train_vectorizer(texts, max_features=config.MAX_FEATURES):
    """
    Train TF-IDF Vectorizer on provided texts.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=config.NGRAM_RANGE,
        stop_words='english'
    )
    X = vectorizer.fit_transform(texts)
    return X, vectorizer

def encode_labels(labels):
    """
    Encode target categories into integers.
    """
    le = LabelEncoder()
    y = le.fit_transform(labels)
    return y, le

def save_transformers(vectorizer, label_encoder):
    """Save transformers for later use in prediction."""
    joblib.dump(vectorizer, config.VECTORIZER_PATH)
    joblib.dump(label_encoder, config.LABEL_ENCODER_PATH)
    print(f"Transformers saved to {config.MODELS_DIR}")
