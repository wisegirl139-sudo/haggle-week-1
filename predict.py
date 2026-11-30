"""Predict hours for test.csv.   python predict.py [--test test.csv] [--out predictions.csv]

Uses model.joblib if it loads; otherwise refits from train.csv (e.g. after a
scikit-learn version change) so the script still runs from a clean checkout.
"""
import argparse, os
import joblib, pandas as pd

from hour_detective.model import HourDetective


def load_or_fit(model_path, train_path):
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception as e:                      # version mismatch, corrupt file...
            print(f"could not load {model_path} ({type(e).__name__}); refitting")
    train = pd.read_csv(train_path)
    return HourDetective().fit(train, train["hours_spent"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="test.csv")
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--out", default="predictions.csv")
    a = ap.parse_args()

    test = pd.read_csv(a.test)
    preds = load_or_fit(a.model, a.train).predict(test)
    pd.DataFrame({"project_id": test["project_id"], "hours_spent": preds}).to_csv(a.out, index=False)
    print(f"wrote {len(preds)} predictions -> {a.out}")


if __name__ == "__main__":
    main()
