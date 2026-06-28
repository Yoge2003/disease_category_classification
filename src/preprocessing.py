import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download necessary NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)
nltk.download('punkt_tab', quiet=True)

class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
        
    def clean_text(self, text: str) -> str:
        """
        Comprehensive NLP cleaning pipeline.
        """
        if not isinstance(text, str):
            return ""
            
        # 1. Lowercase
        text = text.lower()
        
        # 2. Remove URLs
        text = re.sub(r'http[s]?://\S+|www\.\S+', '', text)
        
        # 3. Remove HTML tags
        text = re.sub(r'<[^>]+>', '', text)
        
        # 4. Remove Punctuation and special characters
        # Keep hyphen for medical terms like COVID-19? No, target is covid-19. 
        # But we'll remove most.
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # 5. Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # 6. Tokenization
        tokens = word_tokenize(text)
        
        # 7. Stopword removal & Lemmatization
        cleaned_tokens = [
            self.lemmatizer.lemmatize(token) 
            for token in tokens 
            if token not in self.stop_words and len(token) > 2
        ]
        
        # 8. Whitespace normalization
        return " ".join(cleaned_tokens).strip()

def preprocess_df(df, column_name):
    """
    Apply preprocessor to a dataframe column.
    """
    preprocessor = TextPreprocessor()
    return df[column_name].apply(preprocessor.clean_text)
