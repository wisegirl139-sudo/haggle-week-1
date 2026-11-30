"""Fit on train.csv and save model.joblib.   python train.py [--train train.csv] [--cv]"""
import argparse, time
import joblib, numpy as np, pandas as pd
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import GroupKFold

from hour_detective.model import HourDetective


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train.csv")
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--cv", action="store_true", help="also print 5-fold cross-validated RMSLE")
    a = ap.parse_args()

    df = pd.read_csv(a.train)
    t0 = time.time()
    if a.cv:
        # rows identical apart from project_id are kept in the same fold
        groups = pd.factorize(pd.util.hash_pandas_object(df.drop(columns=["project_id"]), index=False))[0]
        oof = np.zeros(len(df))
        for tr, va in GroupKFold(n_splits=5, shuffle=True, random_state=0).split(df, groups=groups):
            oof[va] = HourDetective().fit(df.iloc[tr], df["hours_spent"].iloc[tr]).predict(df.iloc[va])
        print(f"5-fold CV RMSLE: {root_mean_squared_log_error(df['hours_spent'], oof):.4f}")
    model = HourDetective().fit(df, df["hours_spent"])
    joblib.dump(model, a.out, compress=("xz", 3))
    print(f"trained on {len(df)} projects in {time.time()-t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
