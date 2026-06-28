import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from . import config

def train_multiple_models(X_train, y_train, X_test, y_test):
    """
    Train and compare multiple models.
    """
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE),
        "Linear SVC": LinearSVC(random_state=config.RANDOM_STATE, dual=False),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE)
    }
    
    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = {
            "model": model,
            "accuracy": acc
        }
        print(f"{name} Accuracy: {acc:.4f}")
        
    return results

def get_best_model(results):
    """Find the model with the highest accuracy."""
    best_name = max(results, key=lambda k: results[k]['accuracy'])
    return best_name, results[best_name]['model']

def save_best_model(model):
    """Save the best model to a pkl file."""
    joblib.dump(model, config.BEST_MODEL_PATH)
    print(f"Best model saved to {config.BEST_MODEL_PATH}")
