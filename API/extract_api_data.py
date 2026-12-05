import json
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import time
from requests.exceptions import Timeout, ConnectionError
import os

import pandas as pd
from nba_api.stats.endpoints import LeagueDashPlayerStats


PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw_data_from_api"
SEASON = "2026-27"
ENDPOINTS = {
    "traditional": "Base",
    "advanced": "Advanced",
}


def fetch_player_stats(
    endpoint_name: str,
    measure_type: str,
    run_date: date,
) -> pd.DataFrame:
    """Fetch one stats type, archive its response, and return its DataFrame."""
    
    for attempt in range(3):
        try:
            print(
                f"Fetching {endpoint_name} stats "
                f"- Attempt {attempt + 1}/3",
                flush=True
            )

            response = LeagueDashPlayerStats(
                season=SEASON,
                season_type_all_star="Regular Season",
                measure_type_detailed_defense=measure_type,
                per_mode_detailed="PerGame",
                timeout=60,
                proxy=os.getenv("NBA_API_PROXY")
            )

            break

        except (Timeout, ConnectionError) as e:
            print(f"API request failed: {e}", flush=True)

            if attempt == 2:
                raise

            wait_time = 15 * (2 ** attempt)
            print(f"Retrying in {wait_time} seconds")
            time.sleep(wait_time)

    raw_path = (
        RAW_DATA_DIR
        / endpoint_name
        / f"{endpoint_name}_{run_date:%Y-%m-%d}.json"
    )
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(
        json.dumps(response.get_dict(), indent=2),
        encoding="utf-8",
    )

    player_stats = response.get_data_frames()[0]
    if player_stats.empty:
        raise RuntimeError(
            f"The NBA Stats API returned no {endpoint_name} stats for {SEASON}."
        )

    print(f"Saved raw {endpoint_name} response to {raw_path}")
    return player_stats


def main() -> dict[str, pd.DataFrame]:
    run_date = datetime.now(ZoneInfo("America/New_York")).date()
    return {
        endpoint_name: fetch_player_stats(
            endpoint_name,
            measure_type,
            run_date,
        )
        for endpoint_name, measure_type in ENDPOINTS.items()
    }


if __name__ == "__main__":
    player_dataframes = main()
    traditional_df = player_dataframes["traditional"]
    advanced_df = player_dataframes["advanced"]
