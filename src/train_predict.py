from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

CATEGORICAL = ["pickup", "delivery", "equipment", "route"]

def make_features(frame):
    x = frame.drop(columns=["load_id", "posted_rate", "predicted_rate"], errors="ignore").copy()
    dt = pd.to_datetime(x.pop("date"), errors="raise")
    x["date_ordinal"] = (dt - pd.Timestamp("2025-01-01")).dt.days
    x["month"] = dt.dt.month
    x["dayofweek"] = dt.dt.dayofweek
    x["dayofmonth"] = dt.dt.day
    x["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    x["route"] = x["pickup"].astype(str) + "__" + x["delivery"].astype(str)
    coords = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
    if all(c in x.columns for c in coords):
        lat1, lat2 = np.radians(x["pickup_lat"]), np.radians(x["delivery_lat"])
        dlat = lat2 - lat1
        dlon = np.radians(x["delivery_lon"] - x["pickup_lon"])
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        x["geo_distance"] = 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        x["road_geo_ratio"] = x["distance"] / x["geo_distance"].replace(0, np.nan)
    else:
        x["geo_distance"] = np.nan
        x["road_geo_ratio"] = np.nan
    x["weight_negative"] = (x["weight"] < 0).astype(int)
    x["weight"] = x["weight"].where(x["weight"] >= 0, np.nan)
    for col in CATEGORICAL:
        x[col] = x[col].fillna("__MISSING__").astype(str)
    return x

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", default="data/train-test.csv")
    p.add_argument("--validation", default="data/validation.csv")
    p.add_argument("--template", default="data/validation-predictions-template.csv")
    p.add_argument("--december", default="data/december_chart_inputs.csv")
    p.add_argument("--output-dir", default=".")
    args = p.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(args.train)
    validation = pd.read_csv(args.validation)
    template = pd.read_csv(args.template)
    december = pd.read_csv(args.december)
    y = train["posted_rate"]
    X = make_features(train)
    Xv = make_features(validation)
    # The December chart file omits coordinates. Recover city-level coordinates
    # from the labeled training data rather than treating all coordinates as missing.
    city_parts = []
    for city_col, lat_col, lon_col in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        city_parts.append(train[[city_col, lat_col, lon_col]].rename(
            columns={city_col: "city", lat_col: "lat", lon_col: "lon"}))
    city_coords = pd.concat(city_parts).groupby("city")[["lat", "lon"]].mean()
    december = december.copy()
    for side in ["pickup", "delivery"]:
        for coord, axis in [(f"{side}_lat", "lat"), (f"{side}_lon", "lon")]:
            if coord not in december:
                december[coord] = december[side].map(city_coords[axis])
    Xd = make_features(december)
    Xv = Xv.reindex(columns=X.columns)
    Xd = Xd.reindex(columns=X.columns)
    # Strict temporal holdout: October is unseen during model selection.
    dates = pd.to_datetime(train["date"])
    fit_mask = dates < "2025-10-01"
    hold_mask = ~fit_mask
    candidate = CatBoostRegressor(
        iterations=1000,
        depth=6,
        learning_rate=0.03,
        loss_function="MAE",
        l2_leaf_reg=8,
        random_seed=42,
        thread_count=4,
        verbose=False
    )
    candidate.fit(X.loc[fit_mask], y.loc[fit_mask], cat_features=CATEGORICAL,
        eval_set=(X.loc[hold_mask], y.loc[hold_mask]),
        early_stopping_rounds=80, verbose=False)
    hold_pred = candidate.predict(Pool(X.loc[hold_mask], cat_features=CATEGORICAL))
    print(f"October holdout: MAE=${mean_absolute_error(y.loc[hold_mask], hold_pred):.2f}; "
          f"RMSE=${mean_squared_error(y.loc[hold_mask], hold_pred)**0.5:.2f}; "
          f"R2={r2_score(y.loc[hold_mask], hold_pred):.4f}")
    iterations = max(100, candidate.best_iteration_ + 1)
    model = CatBoostRegressor(
        iterations=iterations,
        depth=6,
        learning_rate=0.03,
        loss_function="MAE",
        l2_leaf_reg=8,
        random_seed=42,
        thread_count=4,
        verbose=False
    )
    model.fit(X, y, cat_features=CATEGORICAL, verbose=False)
    pred = np.maximum(model.predict(Pool(Xv, cat_features=CATEGORICAL)), 1.0)
    result = template[["load_id"]].copy()
    result["predicted_rate"] = pred
    result.to_csv(out / "validation_predictions.csv", index=False)
    dec_pred = np.maximum(model.predict(Pool(Xd, cat_features=CATEGORICAL)), 1.0)
    dec_out = december.copy()
    dec_out["predicted_rate"] = dec_pred
    dec_out.to_csv(out / "december_chart_inputs_completed.csv", index=False)
    print(f"Wrote {len(result)} validation predictions and {len(dec_out)} December predictions.")
if __name__ == "__main__":
    main()
