from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_DIR = Path(__file__).resolve().parent
HISTORICAL_DATA_PATH = (
    PROJECT_DIR / "data" / "NBA_Dataset.csv" / "NBA_Dataset.csv"
)
PREDICTIONS_PATH = PROJECT_DIR / "output" / "predictions.csv"
MODEL_PATH = PROJECT_DIR / "output" / "random_forest.joblib"

MODEL_FEATURES = [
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

st.set_page_config(
    page_title="NBA MVP Lab",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: light;
        --ink: #1b2735;
        --muted: #627184;
        --panel: #ffffff;
        --line: rgba(27, 39, 53, 0.12);
        --orange: #bd5715;
        --blue: #287da3;
    }
    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(40, 125, 163, 0.10), transparent 34%),
            #f4f7fb;
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] {
        background: transparent;
    }
    [data-testid="stHeader"] {
        background: rgba(255, 255, 255, 0.82);
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
    }
    h1, h2, h3 {
        color: var(--ink);
        letter-spacing: -0.035em;
    }
    [data-testid="stNumberInput"] input {
        background: #ffffff;
        color: var(--ink);
    }
    [data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 18px 20px;
    }
    [data-testid="stMetricLabel"] p {
        color: var(--muted);
    }
    .eyebrow {
        color: var(--orange);
        font-size: 0.75rem;
        font-weight: 750;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
    }
    .hero {
        border: 1px solid rgba(189, 87, 21, 0.22);
        border-radius: 22px;
        padding: clamp(24px, 5vw, 52px);
        background:
            radial-gradient(circle at 88% 20%, rgba(40, 125, 163, 0.10), transparent 27%),
            linear-gradient(125deg, #ffffff 0%, #f1f5fa 72%);
        margin: 0.6rem 0 1.5rem;
    }
    .hero h1 {
        font-size: clamp(2.4rem, 6vw, 4.6rem);
        line-height: 1.02;
        margin: 0 0 1rem;
    }
    .hero p {
        max-width: 760px;
        color: #526174;
        font-size: 1.05rem;
        line-height: 1.7;
        margin: 0;
    }
    .panel {
        height: 100%;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.92);
        padding: 20px;
    }
    .panel .number {
        color: var(--orange);
        font-size: 0.78rem;
        font-weight: 750;
        letter-spacing: 0.12em;
    }
    .panel h3 {
        font-size: 1.05rem;
        margin: 0.55rem 0;
    }
    .panel p {
        color: var(--muted);
        font-size: 0.92rem;
        line-height: 1.55;
        margin-bottom: 0;
    }
    .note {
        border-left: 3px solid var(--orange);
        background: rgba(189, 87, 21, 0.07);
        color: #405066;
        padding: 14px 18px;
        border-radius: 0 10px 10px 0;
        line-height: 1.55;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.is_file():
        st.error(f"Could not find {label}: `{path.relative_to(PROJECT_DIR)}`.")
        st.stop()
    return pd.read_csv(path)


def page_heading(eyebrow: str, title: str, description: str) -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.write(description)


def render_overview() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">NBA MVP · DATA TO DECISION</div>
            <h1>Who is shaping<br>the MVP race?</h1>
            <p>
                We turn historical player seasons and team results into a
                season-aware model of MVP award share, then use current NBA
                statistics to create a ranked set of candidates.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    historical = read_csv(HISTORICAL_DATA_PATH, "historical dataset")
    predictions = read_csv(PREDICTIONS_PATH, "prediction results")
    left, middle, right = st.columns(3)
    left.metric("Historical player-seasons", f"{len(historical):,}")
    middle.metric(
        "Seasons covered",
        f"{historical['season'].min()}–{historical['season'].max()}",
    )
    right.metric("Current players scored", f"{len(predictions):,}")

    st.subheader("The project at a glance")
    steps = [
        (
            "01",
            "Start with history",
            "Use player-season performance, team context, and recorded MVP award share.",
        ),
        (
            "02",
            "Prepare candidates",
            "Apply season-aware games-played eligibility and build a consistent feature set.",
        ),
        (
            "03",
            "Train and test",
            "Fit a Random Forest regressor and evaluate it on held-out seasons.",
        ),
        (
            "04",
            "Score the field",
            "Apply the trained model to the current stats feed and rank the predicted scores.",
        ),
    ]
    for row_start in (0, 2):
        columns = st.columns(2)
        for column, step in zip(columns, steps[row_start : row_start + 2]):
            number, title, copy = step
            with column:
                st.markdown(
                    f"""
                    <div class="panel">
                        <div class="number">{number} / PROCESS</div>
                        <h3>{title}</h3>
                        <p>{copy}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    st.write("")
    st.markdown(
        """
        <div class="note">
            These are model estimates, not official award outcomes. The
            historical training examples use season-level statistics, so they
            are best interpreted as an end-of-season ranking exercise—not a
            validated in-season forecast.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dataset() -> None:
    page_heading(
        "03 / SOURCE DATA",
        "The historical dataset",
        "A player-season table combining box-score production, efficiency, "
        "advanced metrics, team performance, and MVP voting results.",
    )
    data = read_csv(HISTORICAL_DATA_PATH, "historical dataset")
    special_season_cutoffs = {1999: 40, 2012: 52, 2020: 50, 2021: 57}
    minimum_games = data["season"].map(special_season_cutoffs).fillna(65)
    candidates = data[data["g"] >= minimum_games]

    metric_columns = st.columns(4)
    metric_columns[0].metric("Rows", f"{len(data):,}")
    metric_columns[1].metric("Features / fields", f"{data.shape[1]}")
    metric_columns[2].metric(
        "Season range", f"{data['season'].min()}–{data['season'].max()}"
    )
    metric_columns[3].metric("Eligible after games filter", f"{len(candidates):,}")

    st.subheader("Dataset preview")
    st.caption("First 10 records from the supplied historical CSV.")
    st.dataframe(data.head(10), width="stretch", hide_index=True)

    st.subheader("What the columns describe")
    data_groups = [
        (
            "Player & season",
            "`season`, `player`, `pos`, `age`, `team_id` identify the player-season and team context.",
        ),
        (
            "Production",
            "Games, minutes, points, rebounds, assists, steals, blocks, and shooting attempts/results.",
        ),
        (
            "Efficiency & impact",
            "Shooting percentages, usage, PER, win shares, plus/minus, and value-over-replacement metrics.",
        ),
        (
            "Team & target",
            "`mov`, `mov_adj`, and `win_loss_pct` describe team performance; `award_share` records MVP voting share.",
        ),
    ]
    group_columns = st.columns(2)
    for column, (title, description) in zip(group_columns * 2, data_groups):
        with column:
            st.markdown(f"**{title}**  \n{description}")

    with st.expander("Browse all fields and missing-value counts"):
        schema = pd.DataFrame(
            {
                "field": data.columns,
                "dtype": data.dtypes.astype(str).values,
                "missing": data.isna().sum().values,
            }
        )
        st.dataframe(schema, width="stretch", hide_index=True)

    st.subheader("Data considerations from the notebook")
    raw_duplicate_count = int(data.duplicated(["season", "player"]).sum())
    candidate_duplicate_count = int(
        candidates.duplicated(["season", "player"]).sum()
    )
    missing_fg3 = int(candidates["fg3_pct"].isna().sum())
    issue_columns = st.columns(3)
    issue_columns[0].metric("Games-played rule", "65 games")
    issue_columns[1].metric("Multi-team player-season duplicates", raw_duplicate_count)
    issue_columns[2].metric("Missing 3P% after eligibility filter", missing_fg3)
    st.markdown(
        f"""
        - **Eligibility is season-aware.** The notebook uses 65 games for most
          seasons, with lower 80%-of-season cutoffs for the 1998–99 lockout,
          2011–12 lockout, and shortened 2019–20 / 2020–21 seasons.
        - **Traded players can appear more than once.** There are
          {raw_duplicate_count} repeated `season` + `player` combinations in
          the source. These rows need a deliberate total-row / team-row policy
          before they are treated as independent examples.
        - **Some 3P% values are missing.** The notebook found the filtered
          missing values are associated with players who attempted no threes,
          and fills `fg3_pct` with zero.
        - **Voting is highly imbalanced.** Most rows have `award_share = 0`;
          the regression model estimates award share rather than a binary MVP
          label.
        """,
    )
    st.caption(
        f"After the notebook's games-played filter: {len(candidates):,} rows; "
        f"{candidate_duplicate_count} repeated player-season keys remain."
    )


def render_modeling() -> None:
    page_heading(
        "05 / MODEL",
        "Random Forest modeling",
        "A supervised regression model estimates historical MVP award share "
        "from player production and team context.",
    )
    if MODEL_PATH.is_file():
        model = joblib.load(MODEL_PATH)
        params = model.get_params()
        model_columns = st.columns(3)
        model_columns[0].metric("Estimator", type(model).__name__)
        model_columns[1].metric("Trees", f"{params.get('n_estimators', '—')}")
        model_columns[2].metric(
            "Minimum leaf size", f"{params.get('min_samples_leaf', '—')}"
        )
    else:
        st.warning(
            "The trained artifact is not present. Model settings shown below "
            "come from the training script."
        )
        model = None
        st.write("**Estimator:** RandomForestRegressor · **Trees:** 300 · "
                 "**Minimum leaf size:** 3 · **Random seed:** 42")

    st.subheader("How it is trained")
    first, second = st.columns([1.15, 0.85])
    with first:
        st.markdown(
            """
            - **Target:** `award_share`, a continuous measure of MVP voting share.
            - **Inputs:** games played, per-game points / rebounds / assists /
              steals / blocks / minutes, shooting and usage metrics, turnover
              rate, offensive rebounding, free-throw attempt rate, and team win
              percentage.
            - **Leakage control:** player/team identifiers and the target itself
              are not model features.
            - **Evaluation:** the supplied split holds out eight seasons
              (1984, 1989, 1994, 1999, 2004, 2009, 2014, 2019), rather than
              randomly splitting rows from the same season.
            """
        )
    with second:
        st.markdown("**Held-out test metrics**")
        metric_columns = st.columns(3)
        metric_columns[0].metric("R²", "0.6937")
        metric_columns[1].metric("MAE", "0.0083")
        metric_columns[2].metric("RMSE", "0.0466")
        st.caption(
            "Metrics from the model training run on the held-out test CSV."
        )

    st.subheader("Model inputs")
    st.dataframe(
        pd.DataFrame({"Feature": MODEL_FEATURES}),
        width="stretch",
        hide_index=True,
        height=300,
    )
    if model is not None and hasattr(model, "feature_importances_"):
        importance = (
            pd.DataFrame(
                {
                    "Feature": MODEL_FEATURES,
                    "Importance": model.feature_importances_,
                }
            )
            .sort_values("Importance", ascending=False)
            .head(8)
            .set_index("Feature")
        )
        st.subheader("Most influential features in this fitted forest")
        st.bar_chart(importance)

    st.markdown(
        """
        <div class="note">
            The model output is a predicted award-share score, not a calibrated
            probability that a player will win. The live feed may represent
            partial-season statistics while the historical training rows are
            season summaries; treat early-season rankings cautiously.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_results() -> None:
    page_heading(
        "01 / RESULTS",
        "Current candidate board",
        "Choose how many players to show from the latest saved prediction file, "
        "ranked by predicted award share.",
    )
    predictions = read_csv(PREDICTIONS_PATH, "prediction results")
    required = {"player", "team_id", "predicted_award_share"}
    missing = required.difference(predictions.columns)
    if missing:
        st.error(f"Prediction file is missing columns: {sorted(missing)}")
        st.stop()

    if predictions.empty:
        st.info("There are no player predictions to display yet.")
        return

    row_count = st.number_input(
        "Number of top players to display",
        min_value=1,
        max_value=len(predictions),
        value=min(10, len(predictions)),
        step=1,
        key="results_row_count",
    )
    top_players = predictions.nlargest(
        int(row_count), "predicted_award_share"
    ).reset_index(drop=True)
    metric_columns = st.columns(3)
    metric_columns[0].metric("Players shown", f"{len(top_players):,}")
    metric_columns[1].metric(
        "Highest predicted share",
        f"{top_players.iloc[0]['predicted_award_share']:.4f}",
    )
    metric_columns[2].metric(
        "Average shown score",
        f"{top_players['predicted_award_share'].mean():.4f}",
    )

    chart_data = top_players.set_index("player")[["predicted_award_share"]]
    st.subheader(f"Top {len(top_players)} predicted scores")
    # st.bar_chart(chart_data, width="stretch")
    st.dataframe(
        top_players[["player", "team_id", "predicted_award_share"]].rename(
            columns={
                "player": "Player",
                "team_id": "Team",
                "predicted_award_share": "Predicted award share",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    modified = datetime.fromtimestamp(PREDICTIONS_PATH.stat().st_mtime).astimezone()
    st.caption(
        f"{len(predictions):,} players scored · file last modified "
        f"{modified:%Y-%m-%d %H:%M %Z}"
    )
    st.markdown(
        """
        <div class="note">
            These scores rank the current input snapshot. They are model
            estimates—not official voting results—and can change as the
            underlying statistics are refreshed.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline() -> None:
    page_heading(
        "04 / DELIVERY",
        "From NBA stats to a ranked list",
        "The project has a historical training path and a current-data scoring "
        "path. The current refresh uses the NBA Stats API and saves files locally.",
    )
    stages = [
        (
            "01 · INGEST",
            "NBA Stats API",
            "`API/extract_api_data.py` requests current-season traditional and "
            "advanced player stats and stores dated raw JSON responses.",
        ),
        (
            "02 · TRANSFORM",
            "Feature table",
            "`API/transform_api_data.py` joins the responses, maps fields to "
            "the model schema, and writes `data/daily_data/final.csv`.",
        ),
        (
            "03 · SCORE",
            "Random Forest",
            "`API/load_api_data.py` loads the saved model, fills missing input "
            "features with training medians, and predicts award-share scores.",
        ),
        (
            "04 · PRESENT",
            "Rank & review",
            "Predictions are written to `output/predictions.csv`; this app "
            "shows the top three and describes the model's limitations.",
        ),
    ]
    for row_start in (0, 2):
        columns = st.columns(2)
        for column, stage in zip(columns, stages[row_start : row_start + 2]):
            eyebrow, title, description = stage
            with column:
                st.markdown(
                    f"""
                    <div class="panel">
                        <div class="number">{eyebrow}</div>
                        <h3>{title}</h3>
                        <p>{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.subheader("Historical model path")
    st.markdown(
        """
        `NBA_Dataset.csv` → season-aware games-played filter and data review →
        season-based train/test CSVs → Random Forest training and evaluation →
        `output/random_forest.joblib`.
        """
    )
    st.subheader("Operational notes")
    st.markdown(
        """
        - The transform step calls the extractor, so a refresh can run with
          `python -m API.transform_api_data`, followed by
          `python -m API.load_api_data`.
        - The app reads saved CSVs and the model artifact; it does not call the
          NBA API or retrain the model when a page loads.
        - Scheduled runners should retain or publish generated output files as
          workflow artifacts because hosted runners are ephemeral.
        - Season-level historical training data does not by itself validate
          predictions made from partial-season snapshots.
        """
    )


st.sidebar.markdown("## 🏀 NBA MVP LAB")
st.sidebar.caption("A season-aware award-share modeling project")
page = st.sidebar.radio(
    "Navigate",
    [
        "Current results",
        "Overview",
        "Historical data",
        "Pipeline",
        "Random Forest",
    ],
    label_visibility="collapsed",
)
st.sidebar.markdown("---")
st.sidebar.caption("Estimates for analysis — not official award outcomes.")

if page == "Overview":
    render_overview()
elif page == "Historical data":
    render_dataset()
elif page == "Random Forest":
    render_modeling()
elif page == "Current results":
    render_results()
else:
    render_pipeline()
