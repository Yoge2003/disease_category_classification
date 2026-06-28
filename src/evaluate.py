import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os
from . import config

def evaluate_model(model, X_test, y_test, label_encoder, model_name):
    """
    Generate evaluation report and confusion matrix.
    """
    y_pred = model.predict(X_test)
    
    # 1. Print metrics
    report = classification_report(
        y_test, 
        y_pred, 
        target_names=label_encoder.classes_
    )
    print(f"Evaluation for {model_name}:\n")
    print(report)
    
    # 2. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=label_encoder.classes_, 
        yticklabels=label_encoder.classes_
    )
    plt.title(f'Confusion Matrix: {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    # Save figure
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.savefig(os.path.join(config.FIGURES_DIR, f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png'))
    plt.close()
    
    return report

def save_report(report_text, filename):
    """Save text report to reports directory."""
    with open(os.path.join(config.REPORTS_DIR, filename), 'w') as f:
        f.write(report_text)
    print(f"Report saved to {filename}")
