
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor, Pool
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from train_predict import make_features, CATEGORICAL


def main():

    train = pd.read_csv("data/train-test.csv")

    dates = pd.to_datetime(train["date"])
    y = train["posted_rate"]
    X = make_features(train)

    configurations = {
        "Current": {
            "depth": 7,
            "learning_rate": 0.05,
            "l2_leaf_reg": 6
        },
        "Conservative": {
            "depth": 6,
            "learning_rate": 0.03,
            "l2_leaf_reg": 8
        },
        "Complex": {
            "depth": 8,
            "learning_rate": 0.03,
            "l2_leaf_reg": 8
        }
    }

    months = [
        ("August", "2025-08-01", "2025-09-01"),
        ("September", "2025-09-01", "2025-10-01"),
        ("October", "2025-10-01", "2025-11-01")
    ]

    results = []

    for config_name, params in configurations.items():

        print(f"\nTesting configuration: {config_name}")

        for month, start, end in months:

            train_mask = dates < start
            valid_mask = (
                (dates >= start) &
                (dates < end)
            )

            X_train = X.loc[train_mask]
            X_valid = X.loc[valid_mask]

            y_train = y.loc[train_mask]
            y_valid = y.loc[valid_mask]

            model = CatBoostRegressor(
                iterations=1000,
                loss_function="MAE",
                random_seed=42,
                thread_count=4,
                verbose=False,
                **params
            )

            model.fit(
                X_train,
                y_train,
                cat_features=CATEGORICAL,
                eval_set=Pool(
                    X_valid,
                    y_valid,
                    cat_features=CATEGORICAL
                ),
                early_stopping_rounds=100,
                verbose=False
            )

            predictions = model.predict(
                Pool(
                    X_valid,
                    cat_features=CATEGORICAL
                )
            )

            mae = mean_absolute_error(
                y_valid, predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_valid, predictions
                )
            )

            r2 = r2_score(y_valid, predictions)

            results.append({
                "Configuration": config_name,
                "Month": month,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "Iterations": model.best_iteration_ + 1
            })

            print(
                f"{month}: MAE=${mae:.2f}, "
                f"RMSE=${rmse:.2f}, R2={r2:.4f}, "
                f"Iterations={model.best_iteration_ + 1}"
            )

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "hyperparameter_results.csv",
        index=False
    )

    summary = results_df.groupby(
        "Configuration"
    )[["MAE", "RMSE", "R2"]].mean()

    print("\n========== CONFIGURATION COMPARISON ==========")
    print(summary.round(3))

    print("\nResults saved to hyperparameter_results.csv")


if __name__ == "__main__":
    main()
