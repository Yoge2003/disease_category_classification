import pandas as pd
from sklearn.model_selection import train_test_split
from src import config, data_loader, preprocessing, feature_engineering, train, evaluate
import os

def run_pipeline():
    print("=== Clinical Trial Disease Classification Pipeline ===")
    
    # 1. Data Loading & Initial Cleaning
    print("\n1. Loading Data...")
    df = data_loader.load_raw_data()
    print(f"Initial Shape: {df.shape}")
    
    df = data_loader.initial_clean(df)
    print(f"Cleaned Shape (Dupl & Missing handled): {df.shape}")
    
    # 2. Text Preprocessing
    print("\n2. Preprocessing Text (NLP Pipeline)...")
    # Using a sample for speed if needed, but here we process all for the best model
    # To save time during build, we could sample, but user wants professional result.
    # We will process 10k rows for efficiency in this environment if necessary, 
    # but let's try the full dataset first as it was 60k rows. 
    # 60k rows NLP shouldn't take more than 2-3 minutes.
    df['cleaned_summary'] = preprocessing.preprocess_df(df, config.FEATURE_COL)
    
    # 3. Saving processed data
    data_loader.save_processed_data(df)
    
    # 4. Feature Engineering
    print("\n3. Feature Engineering...")
    X, vectorizer = feature_engineering.train_vectorizer(df['cleaned_summary'])
    y, label_encoder = feature_engineering.encode_labels(df[config.TARGET_COL])
    feature_engineering.save_transformers(vectorizer, label_encoder)
    
    # 5. Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=config.TEST_SIZE, 
        stratify=y, 
        random_state=config.RANDOM_STATE
    )
    
    # 6. Model Training & Comparison
    print("\n4. Model Training...")
    results = train.train_multiple_models(X_train, y_train, X_test, y_test)
    
    # 7. Model Selection
    best_name, best_model = train.get_best_model(results)
    print(f"\nBest Model: {best_name}")
    train.save_best_model(best_model)
    
    # 8. Final Evaluation
    print("\n5. Generating Evaluation Reports...")
    report = evaluate.evaluate_model(best_model, X_test, y_test, label_encoder, best_name)
    evaluate.save_report(report, "model_report.md")
    
    print("\n=== Pipeline Completed Successfully ===")

if __name__ == "__main__":
    # Ensure models directory exists
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    run_pipeline()
