from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURES = [
    "g",
    "mp_per_g",
    "pts_per_g",
    "trb_per_g",
    "ast_per_g",
    "stl_per_g",
    "blk_per_g",
    "tov_pct",
    "ts_pct",
    "usg_pct",
    "orb_pct",
    "fta_per_fga_pct",
    "win_loss_pct",
]
TARGET = "award_share"


def load_data(project_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data_dir = project_dir / "model" / "data_for_model"
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")

    required_columns = set(FEATURES + [TARGET])
    for name, frame in (("train", train), ("test", test)):
        missing = required_columns.difference(frame.columns)
        if missing:
            raise ValueError(
                f"{name} data is missing required columns: {sorted(missing)}"
            )

    return train, test


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    train, test = load_data(project_dir)

    X_train = train[FEATURES]
    y_train = train[TARGET]
    X_test = test[FEATURES]
    y_test = test[TARGET]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"R2: {r2_score(y_test, predictions):.4f}")
    print(f"MAE: {mean_absolute_error(y_test, predictions):.4f}")
    print(f"RMSE: {mean_squared_error(y_test, predictions) ** 0.5:.4f}")

    output_dir = project_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = output_dir / "random_forest.joblib"
    joblib.dump(model, artifact_path)
    print(f"Saved model artifact to {artifact_path}")


if __name__ == "__main__":
    main()