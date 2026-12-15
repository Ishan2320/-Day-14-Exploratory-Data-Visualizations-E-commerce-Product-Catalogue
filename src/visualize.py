import time
from pathlib import Path
from typing import Dict
import matplotlib
matplotlib.use("Agg")  # Headless backend for CI/CD and servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml


REQUIRED_COLUMNS = {"product_id", "category", "price", "rating", "stock", "discount_pct"}


def load_config(config_path: str = "config.yaml") -> dict:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("Invalid YAML configuration format.")
    return config


def generate_catalogue_data(num_records: int = 10000, seed: int = 42) -> pd.DataFrame:
    if num_records <= 0:
        raise ValueError("num_records must be greater than zero.")
    rng = np.random.default_rng(seed)

    categories = ["Electronics", "Apparel", "Home & Kitchen", "Books", "Sports"]
    category_col = rng.choice(categories, size=num_records)

    price = rng.lognormal(mean=3.9, sigma=0.65, size=num_records).round(2)
    discount_pct = np.clip(rng.normal(loc=18.0, scale=10.0, size=num_records), 0, 75).round(1)
    # Induce realistic correlation between discount, rating, and stock
    rating = np.clip(
        3.8 + 0.008 * discount_pct + rng.normal(0, 0.45, size=num_records), 1.0, 5.0
    ).round(2)
    stock = np.clip(
        (250 - 0.35 * price + rng.normal(0, 40, size=num_records)).astype(int), 0, 600
    )

    return pd.DataFrame(
        {
            "product_id": [f"SKU-{i:06d}" for i in range(num_records)],
            "category": category_col,
            "price": price,
            "rating": rating,
            "stock": stock,
            "discount_pct": discount_pct,
        }
    )


def validate_data(df: pd.DataFrame, numeric_cols: list) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input data must be a pandas DataFrame.")
    if df.empty:
        raise ValueError("Input DataFrame cannot be empty.")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    for col in numeric_cols:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Column '{col}' must exist and be numeric.")
    if df[numeric_cols].isna().all().any():
        raise ValueError("One or more numeric columns contain only NaN values.")


def save_feature_heatmap(df: pd.DataFrame, numeric_cols: list, out_dir: Path, viz_cfg: dict) -> Path:
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(viz_cfg["figure_width"], viz_cfg["figure_height"]))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("E-Commerce Feature Correlation Heatmap (10,000 Records)")
    plt.tight_layout()
    out_path = out_dir / "feature_correlation_heatmap.png"
    fig.savefig(out_path, dpi=viz_cfg["dpi"])
    plt.close(fig)
    return out_path


def save_visual_correlations(df: pd.DataFrame, out_dir: Path, viz_cfg: dict) -> Path:
    # Subsample for scatter density clarity while using full dataset for regression/joint trend
    sample_df = df.sample(n=min(2000, len(df)), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(viz_cfg["figure_width"] + 2, viz_cfg["figure_height"]))

    sns.regplot(
        data=sample_df,
        x="discount_pct",
        y="rating",
        scatter_kws={"alpha": 0.25, "s": 15},
        line_kws={"color": "crimson"},
        ax=axes[0],
    )
    axes[0].set_title("Discount % vs. Customer Rating")

    sns.boxplot(
        data=df,
        x="category",
        y="price",
        palette=viz_cfg["color_palette"],
        hue="category",
        legend=False,
        showfliers=False,
        ax=axes[1],
    )
    axes[1].set_title("Price Distribution by Product Category")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    out_path = out_dir / "visual_correlations.png"
    fig.savefig(out_path, dpi=viz_cfg["dpi"])
    plt.close(fig)
    return out_path


def save_distribution_curves(df: pd.DataFrame, out_dir: Path, viz_cfg: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(viz_cfg["figure_width"] + 2, viz_cfg["figure_height"]))

    sns.histplot(df["price"], bins=50, kde=True, color="teal", ax=axes[0])
    axes[0].set_xlim(0, df["price"].quantile(0.98))
    axes[0].set_title("Product Price Distribution & KDE Curve")

    sns.kdeplot(
        data=df,
        x="rating",
        hue="category",
        fill=True,
        common_norm=False,
        alpha=0.3,
        ax=axes[1],
    )
    axes[1].set_title("Rating Density Curves Across Categories")

    plt.tight_layout()
    out_path = out_dir / "distribution_curves.png"
    fig.savefig(out_path, dpi=viz_cfg["dpi"])
    plt.close(fig)
    return out_path


def run_visualization_pipeline(config_path: str = "config.yaml") -> Dict[str, float]:
    timings = {}
    t0 = time.perf_counter()

    config = load_config(config_path)
    data_cfg = config["data"]
    viz_cfg = config["visualization"]

    df = generate_catalogue_data(
        num_records=data_cfg["num_records"],
        seed=data_cfg["random_seed"],
    )
    validate_data(df, data_cfg["numeric_cols"])
    timings["load_and_validate_sec"] = round(time.perf_counter() - t0, 4)

    out_dir = Path(viz_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t1 = time.perf_counter()
    save_feature_heatmap(df, data_cfg["numeric_cols"], out_dir, viz_cfg)
    timings["heatmap_sec"] = round(time.perf_counter() - t1, 4)

    t2 = time.perf_counter()
    save_visual_correlations(df, out_dir, viz_cfg)
    timings["correlations_sec"] = round(time.perf_counter() - t2, 4)

    t3 = time.perf_counter()
    save_distribution_curves(df, out_dir, viz_cfg)
    timings["distributions_sec"] = round(time.perf_counter() - t3, 4)

    timings["total_sec"] = round(time.perf_counter() - t0, 4)

    print("=== E-Commerce EDA Visualizations Report ===")
    print(f"Records processed: {len(df)} | Charts saved to: {out_dir.resolve()}")
    for stage, sec in timings.items():
        print(f"  {stage}: {sec}s")

    return timings


if __name__ == "__main__":
    run_visualization_pipeline()
