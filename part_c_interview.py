"""
Part C — Interview Ready
Day 16 PM Session Take-Home Assignment

Q1: Violin plot vs box plot (written answer — see comments)
Q2: plot_numerical_eda() function
Q3: Chart critique (written answer — see comments)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

# ──────────────────────────────────────────────
# Q1 — Violin plot vs Box plot (Written Answer)
# ──────────────────────────────────────────────
"""
Q1 ANSWER:
----------
Use a VIOLIN PLOT instead of a box plot when you want to understand
the full shape of the distribution, not just its summary statistics.

A box plot shows:
  - Median (middle line)
  - IQR (box edges Q1 and Q3)
  - Whiskers (1.5×IQR)
  - Individual outliers (dots)

A violin plot shows everything above PLUS:
  - The full probability density (KDE) on both sides of the central axis
  - Multi-modal distributions — if data has two peaks, the violin shows
    two "bumps"; the box plot would just show a wide IQR with no hint
    of bimodality
  - Skew shape is visually obvious from the fat/thin sections
  - Where values are most concentrated (not just the median)

When to prefer violin:
  - You suspect the data may have multiple modes (e.g., two age groups
    in a customer dataset)
  - You want to compare distribution shapes across several categories
    at once
  - The audience is comfortable with density plots

When to stick with box plot:
  - You need to emphasize exact median/IQR numbers
  - The sample size is small (KDE is unreliable with < ~30 points)
  - You need a clean, minimal chart for a non-technical audience
"""

# ──────────────────────────────────────────────
# Q2 — plot_numerical_eda() using Matplotlib OO API
# ──────────────────────────────────────────────

def plot_numerical_eda(df: pd.DataFrame, filename: str = "eda_numerics.png") -> None:
    """
    For every numerical column in df, produces a 1×3 panel:
      col 0 — Histogram
      col 1 — Box plot
      col 2 — QQ plot (quantile-quantile against normal distribution)

    Parameters
    ----------
    df       : pandas DataFrame (can contain mixed-type columns)
    filename : path to save the output PNG

    Uses the Matplotlib Object-Oriented API throughout.
    Skips non-numeric columns automatically.
    """
    # keep only numeric columns
    num_cols = df.select_dtypes(include='number').columns.tolist()

    if not num_cols:
        print("No numerical columns found in dataframe.")
        return

    n_cols_in_df = len(num_cols)
    fig, axes = plt.subplots(
        nrows=n_cols_in_df,
        ncols=3,
        figsize=(14, 4 * n_cols_in_df)
    )
    fig.suptitle("Numerical EDA — Histogram | Box Plot | QQ Plot",
                 fontsize=14, fontweight='bold', y=1.01)

    # make axes 2-D even if there's only 1 numeric column
    if n_cols_in_df == 1:
        axes = axes[np.newaxis, :]

    for row_idx, col in enumerate(num_cols):
        series = df[col].dropna()
        ax_hist, ax_box, ax_qq = axes[row_idx]

        # ── Histogram ──
        ax_hist.hist(series, bins=30, color="#4C72B0", edgecolor="white",
                     linewidth=0.5, density=True, alpha=0.85)
        # overlay KDE
        kde_x = np.linspace(series.min(), series.max(), 200)
        kde = stats.gaussian_kde(series)
        ax_hist.plot(kde_x, kde(kde_x), color="red", lw=1.5, label="KDE")
        ax_hist.axvline(series.mean(), color="green", lw=1.2,
                        linestyle="--", label=f"μ={series.mean():.2f}")
        ax_hist.set_title(f"{col} — Histogram", fontsize=10)
        ax_hist.set_xlabel(col, fontsize=8)
        ax_hist.set_ylabel("Density", fontsize=8)
        ax_hist.legend(fontsize=7)

        # ── Box Plot ──
        bp = ax_box.boxplot(series, vert=True, patch_artist=True,
                            widths=0.4,
                            boxprops=dict(facecolor="#4C72B0", alpha=0.7),
                            medianprops=dict(color="red", lw=2),
                            flierprops=dict(marker='o', markerfacecolor='gray',
                                            markersize=3, alpha=0.4))
        ax_box.set_title(f"{col} — Box Plot", fontsize=10)
        ax_box.set_xlabel(col, fontsize=8)
        ax_box.set_ylabel("Value", fontsize=8)
        ax_box.set_xticks([])

        # ── QQ Plot ──
        stats.probplot(series, dist="norm", plot=ax_qq)
        ax_qq.get_lines()[0].set(markerfacecolor="#4C72B0", markersize=3, alpha=0.5)
        ax_qq.get_lines()[1].set(color="red", lw=1.5)
        ax_qq.set_title(f"{col} — QQ Plot", fontsize=10)
        ax_qq.set_xlabel("Theoretical Quantiles", fontsize=8)
        ax_qq.set_ylabel("Sample Quantiles", fontsize=8)

    plt.tight_layout()
    fig.savefig(filename, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved: {filename}")


# ── Demo run ──
if __name__ == "__main__":
    np.random.seed(42)
    n = 1200
    sample_df = pd.DataFrame({
        "age":            np.random.normal(35, 10, n).clip(18, 70).astype(float),
        "annual_income":  np.random.normal(55000, 18000, n).clip(15000, 120000),
        "spending_score": np.random.normal(50, 20, n).clip(1, 100),
        "purchase_amount":np.random.exponential(200, n).clip(10, 1500),
        "region":         np.random.choice(["North", "South", "East", "West"], n),  # non-numeric, will be skipped
    })

    plot_numerical_eda(sample_df, filename="eda_numerics.png")


# ──────────────────────────────────────────────
# Q3 — Chart Critique (Written Answer)
# ──────────────────────────────────────────────
"""
Q3 ANSWER — Chart Critiques
----------------------------

(a) 3D Pie Chart with 12 Segments for Market Share
    PROBLEM:
      - 3D perspective distorts the area of each slice — segments at the
        "front" of the pie appear larger than they actually are.
      - 12 segments is far too many; human eyes struggle to compare
        more than 5–6 slices accurately even in 2D.
      - The combination makes it almost impossible to judge which segment
        has the 3rd or 4th largest share.
    BETTER ALTERNATIVE:
      → Horizontal bar chart sorted in descending order.
        Bars are easy to rank, lengths are accurately judged, and 12 bars
        fit comfortably with clear labels. If grouping is possible, a
        stacked bar chart could also work.

(b) Line Chart for Survey Scores Across 5 Unordered Categories
    PROBLEM:
      - A line chart implies continuity or a trend between adjacent points.
      - When the x-axis categories are unordered (e.g., "Finance",
        "Marketing", "HR", "Sales", "IT"), connecting them with a line
        is misleading — it suggests that moving from one department to
        another is a sequential progression.
    BETTER ALTERNATIVE:
      → Bar chart (vertical or horizontal). Each category gets its own
        independent bar, making discrete comparisons clear without the
        false implication of a trend. A dot/lollipop chart also works
        well for a clean, minimal look.

(c) Scatter Plot with 500k Points and No Transparency
    PROBLEM:
      - With 500,000 overlapping solid points, most of the chart area
        is a solid black blob. Dense regions are completely hidden —
        you cannot see where the majority of data lies.
      - It is impossible to detect clusters, correlations, or outliers.
    BETTER ALTERNATIVES:
      → Set alpha=0.02–0.05 (transparency) so density becomes visible
        through colour intensity (overplotting as a feature).
      → Hexbin plot (plt.hexbin) or 2D KDE density plot, which
        aggregate counts into bins and use a colour scale to show
        density — much more informative at this scale.
      → Randomly sample 5–10k points for the scatter and annotate with
        "n=500k" to preserve visual clarity.
"""
