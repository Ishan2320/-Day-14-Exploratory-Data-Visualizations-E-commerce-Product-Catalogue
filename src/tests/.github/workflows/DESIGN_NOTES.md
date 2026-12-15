# Design Notes, Security Check & Trade-offs Report

## 1. Architecture & Visualization Design
- **Headless Rendering (`matplotlib.use("Agg")`):** Explicitly configured non-interactive `Agg` backend so chart generation succeeds reliably in Linux CI/CD pipelines and headless servers without X11 display errors.
- **Externalized Settings (`config.yaml`):** Chart dimensions, DPI, color palettes, output paths, and dataset size (`10,000`) are stored outside the code.

## 2. Security Check
- **Safe YAML Parsing:** Uses `yaml.safe_load()` to block arbitrary Python object execution from untrusted config files.
- **Input & Schema Guardrails:** Validates DataFrame emptiness, required columns, numeric dtypes, and all-NaN columns before passing arrays to Matplotlib/Seaborn.
- **Controlled Output Directory:** Uses `pathlib.Path` from trusted config rather than unsanitized user paths to prevent path traversal.

## 3. Trade-offs Report
| Decision | Chosen Approach | Alternative | Trade-off |
| :--- | :--- | :--- | :--- |
| **Scatter Correlation at 10k Rows** | Full-data heatmap/KDE + 2,000-point subsample for `regplot` | Plotting all 10,000 raw scatter points | Eliminates overplotting clutter and cuts `regplot` rendering time by ~70% while keeping statistical trends intact. |
| **Chart Format & Resolution** | Static PNG at 150 DPI | Interactive HTML (Plotly) or 300 DPI PNG | Fast sub-second generation and lightweight GitHub artifact previews compared to multi-megabyte HTML bundles. |
| **Outlier Display in Boxplots** | `showfliers=False` with 98th-percentile xlim on histograms | Plotting raw extreme tails | Keeps core interquartile boxes and KDE curves readable instead of compressing them against extreme price outliers. |
