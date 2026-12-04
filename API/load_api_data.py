from pathlib import Path

import joblib
import pandas as pd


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


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    daily_path = project_dir / "data" / "daily_data" / "final.csv"
    model_path = project_dir / "output" / "random_forest.joblib"

    daily_data = pd.read_csv(daily_path)
    model = joblib.load(model_path)

    missing_features = set(FEATURES).difference(daily_data.columns)
    if missing_features:
        raise ValueError(
            f"Daily data is missing required model features: {sorted(missing_features)}"
        )

    training_path = project_dir / "model" / "data_for_model" / "train.csv"
    training_data = pd.read_csv(training_path)
    feature_medians = training_data[FEATURES].median()

    model_input = daily_data[FEATURES].fillna(feature_medians)
    daily_data["predicted_award_share"] = model.predict(model_input)

    output_dir = project_dir / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "predictions.csv"
    daily_data.to_csv(output_path, index=False)
    print(f"Saved {len(daily_data)} predictions to {output_path}")


if __name__ == "__main__":
    main()