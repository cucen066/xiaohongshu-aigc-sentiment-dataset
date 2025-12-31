import argparse
from pathlib import Path

import pandas as pd
import plotly.express as px

from utils import PROCESSED_DIR, TREND_DIR, ensure_dir


def compute_trends(data: pd.DataFrame, window: int = 7) -> pd.DataFrame:
    if "date" not in data.columns:
        raise ValueError("Processed data must contain 'date' column")

    grouped = (
        data.groupby(["theme", "date"]).agg(
            total=("sentiment_label", "count"),
            positive_rate=("sentiment_label", "mean"),
        )
    ).reset_index()
    grouped["negative_rate"] = 1 - grouped["positive_rate"]

    grouped = grouped.sort_values(["theme", "date"])

    grouped["rolling_mean"] = grouped.groupby("theme")["negative_rate"].transform(
        lambda s: s.rolling(window, min_periods=3).mean()
    )
    grouped["rolling_std"] = grouped.groupby("theme")["negative_rate"].transform(
        lambda s: s.rolling(window, min_periods=3).std()
    )
    grouped["alert"] = grouped["negative_rate"] > (
        grouped["rolling_mean"] + 2 * grouped["rolling_std"].fillna(0)
    )

    return grouped


def plot_trends(trend_df: pd.DataFrame, output_html: Path) -> None:
    ensure_dir(output_html.parent)
    fig = px.line(
        trend_df,
        x="date",
        y="negative_rate",
        color="theme",
        hover_data={"total": True, "rolling_mean": True, "rolling_std": True},
        title="Negative Rate Trend by Theme",
    )
    fig.write_html(output_html)


def run_trend_analysis(
    data_path: Path = PROCESSED_DIR / "processed_comments.csv",
    output_dir: Path = TREND_DIR,
) -> pd.DataFrame:
    data = pd.read_csv(data_path)
    if "date" not in data.columns or "sentiment_label" not in data.columns:
        raise ValueError("Processed data must contain 'date' and 'sentiment_label'")

    data["date"] = pd.to_datetime(data["date"])

    trend_df = compute_trends(data)

    ensure_dir(output_dir)
    trend_csv = output_dir / "theme_trends.csv"
    trend_df.to_csv(trend_csv, index=False, encoding="utf-8")

    alerts = trend_df[trend_df["alert"]]
    alerts.to_csv(output_dir / "trend_alerts.csv", index=False, encoding="utf-8")

    plot_trends(trend_df, output_dir / "trend_plot.html")

    return trend_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute theme-level negative rate trends")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=PROCESSED_DIR / "processed_comments.csv",
        help="Processed CSV path",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TREND_DIR,
        help="Directory to write trend outputs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = run_trend_analysis(args.data_path, args.output_dir)
    print(f"Saved trend outputs to {args.output_dir} with {len(df)} rows")
