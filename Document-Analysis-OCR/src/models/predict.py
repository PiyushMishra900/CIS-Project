"""Load saved classifier and predict label for input text."""
import argparse
import joblib
import os

def predict(model_path, texts):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = joblib.load(model_path)
    preds = model.predict(texts)
    return preds

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--text', required=True)
    args = parser.parse_args()
    res = predict(args.model, [args.text])
    print(res[0])