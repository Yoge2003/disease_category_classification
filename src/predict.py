import joblib
from . import config
from .preprocessing import TextPreprocessor

class DiseasePredictor:
    def __init__(self):
        # Load models
        self.vectorizer = joblib.load(config.VECTORIZER_PATH)
        self.label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
        self.model = joblib.load(config.BEST_MODEL_PATH)
        self.preprocessor = TextPreprocessor()
        
    def predict(self, text: str) -> str:
        """
        Full prediction pipeline: Preprocess -> Vectorize -> Predict -> Decode
        """
        # 1. Preprocess
        cleaned_text = self.preprocessor.clean_text(text)
        
        # 2. Vectorize
        vector = self.vectorizer.transform([cleaned_text])
        
        # 3. Predict
        prediction_idx = self.model.predict(vector)[0]
        
        # 4. Decode
        disease_category = self.label_encoder.inverse_transform([prediction_idx])[0]
        
        return disease_category

    def predict_proba(self, text: str):
        """
        Get prediction probabilities if supported by the model.
        """
        cleaned_text = self.preprocessor.clean_text(text)
        vector = self.vectorizer.transform([cleaned_text])
        
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vector)[0]
            indices = probs.argsort()[::-1]
            return [(self.label_encoder.classes_[i], probs[i]) for i in indices]
        return None
