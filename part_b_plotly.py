"""
Part B — Interactive Charts with Plotly Express
Day 16 PM Session Take-Home Assignment
Recreates 3 Matplotlib/Seaborn charts as interactive Plotly charts
and saves them as HTML files.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ── Recreate the same dataset (replace with pd.read_csv in real run) ──
np.random.seed(42)
n = 1200

data = {
    "age":            np.random.normal(35, 10, n).clip(18, 70).astype(int),
    "annual_income":  np.random.normal(55000, 18000, n).clip(15000, 120000),
    "spending_score": np.random.normal(50, 20, n).clip(1, 100),
    "purchase_amount":np.random.exponential(200, n).clip(10, 1500),
    "visit_frequency":np.random.poisson(8, n).clip(1, 30),
    "satisfaction":   np.random.normal(3.5, 0.8, n).clip(1, 5),
    "discount_used":  np.random.beta(2, 5, n) * 50,
    "region":         np.random.choice(["North", "South", "East", "West"], n),
    "customer_type":  np.random.choice(["Regular", "Premium", "VIP"], n,
                                       p=[0.6, 0.3, 0.1]),
    "churn":          np.random.choice([0, 1], n, p=[0.78, 0.22]),
}
df = pd.DataFrame(data)

# ── Chart 1: Histogram with marginal rug (replaces seaborn histplot+KDE) ──
fig1 = px.histogram(
    df, x="annual_income", nbins=40,
    marginal="rug",               # extra info not possible in static plots
    title="Distribution of Annual Income (Interactive)",
    labels={"annual_income": "Annual Income ($)"},
    color_discrete_sequence=["#4C72B0"],
    opacity=0.8,
    template="plotly_white"
)
fig1.update_layout(
    xaxis_title="Annual Income ($)",
    yaxis_title="Count",
    title_font_size=16,
    showlegend=False,
    bargap=0.05
)
fig1.write_html("plotly_histogram.html")
print("Saved: plotly_histogram.html")

# ── Chart 2: Scatter plot (replaces sns.regplot) ──
# Plotly lets you hover over individual points — impossible in static charts
fig2 = px.scatter(
    df, x="annual_income", y="purchase_amount",
    color="customer_type",
    hover_data=["age", "spending_score", "region"],
    trendline="ols",              # adds OLS regression line per group
    title="Annual Income vs Purchase Amount by Customer Type",
    labels={
        "annual_income": "Annual Income ($)",
        "purchase_amount": "Purchase Amount ($)",
        "customer_type": "Customer Type"
    },
    color_discrete_map={"Regular": "#4C72B0", "Premium": "#DD8452", "VIP": "#55A868"},
    opacity=0.5,
    template="plotly_white"
)
fig2.update_traces(marker=dict(size=5))
fig2.update_layout(title_font_size=16)
fig2.write_html("plotly_scatter.html")
print("Saved: plotly_scatter.html")

# ── Chart 3: Box plot (replaces seaborn boxplot) ──
# Plotly box plots allow clicking legend items to toggle groups
fig3 = px.box(
    df, x="customer_type", y="purchase_amount",
    color="customer_type",
    points="outliers",            # shows all outlier points on hover
    category_orders={"customer_type": ["Regular", "Premium", "VIP"]},
    title="Purchase Amount Distribution by Customer Type",
    labels={
        "customer_type": "Customer Type",
        "purchase_amount": "Purchase Amount ($)"
    },
    color_discrete_map={"Regular": "#4C72B0", "Premium": "#DD8452", "VIP": "#55A868"},
    template="plotly_white"
)
fig3.update_layout(
    title_font_size=16,
    showlegend=False,
    xaxis_title="Customer Type",
    yaxis_title="Purchase Amount ($)"
)
fig3.write_html("plotly_boxplot.html")
print("Saved: plotly_boxplot.html")

# ──────────────────────────────────────────────
# Analysis: 2 insights easier in interactive vs static charts
# ──────────────────────────────────────────────
print("""
─────────────────────────────────────────────────────────
INSIGHTS: Interactive vs Static
─────────────────────────────────────────────────────────

1. IDENTIFYING INDIVIDUAL OUTLIERS
   In the scatter plot (Chart 2), hovering over any point instantly
   reveals the customer's age, region, and spending score. In the
   static seaborn version you can only see clusters — you cannot
   drill into a specific dot to find out which customer it represents.
   This is critical for anomaly detection and targeted campaigns.

2. MULTI-LAYER FILTERING / COMPARISON
   In the box plot (Chart 3), clicking "Regular" in the legend hides
   that group so you can focus on VIP vs Premium. This kind of
   on-the-fly group toggling is impossible in a saved PNG. Similarly,
   in the scatter chart's OLS trendline, you can isolate one customer
   segment's trendline by clicking the others off, making per-segment
   regression analysis intuitive without re-running code.
─────────────────────────────────────────────────────────
""")
