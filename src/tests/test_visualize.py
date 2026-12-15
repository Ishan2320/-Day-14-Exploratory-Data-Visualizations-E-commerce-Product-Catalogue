from pathlib import Path
import pandas as pd
import pytest
from src.visualize import (
    generate_catalogue_data,
    load_config,
    run_visualization_pipeline,
    save_distribution_curves,
    save_feature_heatmap,
    save_visual_correlations,
    validate_data,
)


@pytest.fixture
def config():
    return load_config("config.yaml")


def test_10k_visualization_benchmark(tmp_path, monkeypatch):
    timings = run_visualization_pipeline("config.yaml")
    assert timings["total_sec"] < 10.0
    for chart_name in [
        "feature_correlation_heatmap.png",
        "visual_correlations.png",
        "distribution_curves.png",
    ]:
        chart_path = Path("outputs/charts") / chart_name
        assert chart_path.exists()
        assert chart_path.stat().st_size > 1000


def test_empty_dataframe_raises(config):
    with pytest.raises(ValueError, match="empty"):
        validate_data(pd.DataFrame(), config["data"]["numeric_cols"])


def test_missing_columns_raises(config):
    df = pd.DataFrame({"product_id": ["P1"], "price": [25.0]})
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_data(df, config["data"]["numeric_cols"])


def test_non_numeric_column_raises(config):
    df = generate_catalogue_data(num_records=20, seed=42)
    df["price"] = "not_a_number"
    with pytest.raises(TypeError, match="numeric"):
        validate_data(df, config["data"]["numeric_cols"])


def test_single_row_and_constant_values_edge_case(tmp_path, config):
    df = pd.DataFrame(
        {
            "product_id": ["P1", "P2"],
            "category": ["Books", "Books"],
            "price": [50.0, 50.0],
            "rating": [4.0, 4.0],
            "stock": [100, 100],
            "discount_pct": [10.0, 10.0],
        }
    )
    p1 = save_feature_heatmap(df, config["data"]["numeric_cols"], tmp_path, config["visualization"])
    p2 = save_visual_correlations(df, tmp_path, config["visualization"])
    p3 = save_distribution_curves(df, tmp_path, config["visualization"])
    assert p1.exists() and p2.exists() and p3.exists()
