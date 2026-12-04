
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .extract_api_data import main as fetch_player_dataframes
else:
    from API.extract_api_data import main as fetch_player_dataframes

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = PROJECT_DIR / "data" / "daily_data" / "final.csv"
FEATURES = [
    "g", "mp_per_g",
    "pts_per_g", "trb_per_g", "ast_per_g",
    "stl_per_g", "blk_per_g", "tov_pct",
    "ts_pct", "usg_pct",
    "orb_pct", "fta_per_fga_pct",
    "win_loss_pct",
]


def build_final_dataframe(
    traditional: pd.DataFrame,
    advanced: pd.DataFrame,
) -> pd.DataFrame:
    required_traditional = [
        "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GP", "MIN", "PTS",
        "REB", "AST", "STL", "BLK", "TOV", "FGA", "FTA", "W_PCT",
    ]
    required_advanced = ["PLAYER_ID", "TS_PCT", "USG_PCT", "OREB_PCT"]

    missing_traditional = [
        column for column in required_traditional if column not in traditional
    ]
    missing_advanced = [
        column for column in required_advanced if column not in advanced
    ]
    if missing_traditional or missing_advanced:
        raise ValueError(
            "Missing required API columns: "
            f"traditional={missing_traditional}, advanced={missing_advanced}"
        )

    advanced_subset = advanced[
        ["PLAYER_ID", "TS_PCT", "USG_PCT", "OREB_PCT"]
    ]
    df = traditional.merge(
        advanced_subset,
        on="PLAYER_ID",
        how="inner",
        validate="one_to_one",
    )

    df["player"] = df["PLAYER_NAME"]
    df["team_id"] = df["TEAM_ID"]
    df["g"] = df["GP"]

    # The API requests PerGame stats, so these fields are already per game.
    df["mp_per_g"] = df["MIN"]
    df["pts_per_g"] = df["PTS"]
    df["trb_per_g"] = df["REB"]
    df["ast_per_g"] = df["AST"]
    df["stl_per_g"] = df["STL"]
    df["blk_per_g"] = df["BLK"]
    df["tov_pct"] = (
        100 * df["TOV"] / (df["FGA"] + 0.44 * df["FTA"] + df["TOV"])
    )

    df["ts_pct"] = df["TS_PCT"]
    df["usg_pct"] = df["USG_PCT"] * 100
    df["orb_pct"] = df["OREB_PCT"] * 100
    df["fta_per_fga_pct"] = df["FTA"] / df["FGA"]
    df["win_loss_pct"] = df["W_PCT"]

    df = df.replace([np.inf, -np.inf], np.nan)
    return df[["PLAYER_ID", "player", "team_id"] + FEATURES].copy()


def main() -> pd.DataFrame:
    player_dataframes = fetch_player_dataframes()
    final = build_final_dataframe(
        player_dataframes["traditional"],
        player_dataframes["advanced"],
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(final)} mapped player rows to {OUTPUT_FILE}")
    return final


if __name__ == "__main__":
    final = main()
    X_current = final[FEATURES]
    print(final.head())
