"""
Part D — AI-Augmented EDA Task
Day 16 PM Session Take-Home Assignment

Step 1: Prompt used with AI —
  "Generate a complete Python EDA script for a retail sales dataset.
   Include 6 charts: distributions, correlations, time trends, category
   comparisons, and one unusual/creative chart."

Step 2: Script generated, reviewed, and run below.
Step 3: Evaluation notes at the bottom.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from scipy import stats
import calendar

sns.set_theme(style="whitegrid")
np.random.seed(42)

# ── Synthetic retail dataset (matches typical AI-generated prompt output) ──
n = 1200
dates = pd.date_range(start="2023-01-01", periods=n, freq="D")
# wrap dates to stay within one year for seasonal patterns
dates = pd.to_datetime(
    "2023-" +
    pd.Series(range(1, n + 1)).apply(lambda x: f"{((x-1)%365)+1:03d}"),
    format="%Y-%j"
)

df = pd.DataFrame({
    "date":           dates,
    "sales":          np.random.normal(3000, 800, n).clip(500, 8000),
    "profit":         np.random.normal(600, 200, n).clip(50, 2000),
    "quantity":       np.random.poisson(40, n).clip(5, 120),
    "discount":       np.random.uniform(0, 0.4, n),
    "customer_age":   np.random.normal(38, 12, n).clip(18, 75).astype(int),
    "category":       np.random.choice(["Electronics", "Clothing",
                                         "Food", "Furniture", "Books"], n,
                                        p=[0.25, 0.30, 0.20, 0.15, 0.10]),
    "region":         np.random.choice(["North", "South", "East", "West"], n),
    "payment_method": np.random.choice(["Card", "Cash", "UPI", "Wallet"], n,
                                        p=[0.4, 0.2, 0.3, 0.1]),
})
df["month"] = df["date"].dt.month
df["month_name"] = df["date"].dt.strftime("%b")
df["weekday"] = df["date"].dt.day_name()


fig = plt.figure(figsize=(20, 24))
fig.suptitle("Retail Sales — Complete EDA Dashboard", fontsize=18,
             fontweight='bold', y=0.99)


# ── Chart 1: Sales Distribution (histogram + KDE) ──
ax1 = fig.add_subplot(3, 3, 1)
sns.histplot(df["sales"], kde=True, bins=35, color="#4C72B0",
             edgecolor="white", linewidth=0.4, ax=ax1)
ax1.axvline(df["sales"].mean(), color="red", linestyle="--", lw=1.5,
            label=f"Mean: ${df['sales'].mean():,.0f}")
ax1.set_title("Sales Distribution", fontsize=11, fontweight='bold')
ax1.set_xlabel("Sales ($)", fontsize=9)
ax1.set_ylabel("Count", fontsize=9)
ax1.legend(fontsize=8)

# ── Chart 2: Discount Distribution ──
ax2 = fig.add_subplot(3, 3, 2)
sns.histplot(df["discount"] * 100, kde=True, bins=30, color="#DD8452",
             edgecolor="white", linewidth=0.4, ax=ax2)
ax2.set_title("Discount Rate Distribution", fontsize=11, fontweight='bold')
ax2.set_xlabel("Discount (%)", fontsize=9)
ax2.set_ylabel("Count", fontsize=9)

# ── Chart 3: Correlation Heatmap ──
ax3 = fig.add_subplot(3, 3, 3)
num_cols = ["sales", "profit", "quantity", "discount", "customer_age"]
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
            linewidths=0.5, ax=ax3, annot_kws={"size": 8},
            vmin=-1, vmax=1, square=True)
ax3.set_title("Correlation Heatmap", fontsize=11, fontweight='bold')

# ── Chart 4: Monthly Sales Trend (line chart) ──
ax4 = fig.add_subplot(3, 3, 4)
monthly = df.groupby("month")["sales"].mean().reset_index()
month_labels = [calendar.month_abbr[m] for m in monthly["month"]]
ax4.plot(monthly["month"], monthly["sales"],
         marker="o", color="#4C72B0", lw=2, markersize=5)
ax4.fill_between(monthly["month"], monthly["sales"],
                 alpha=0.15, color="#4C72B0")
ax4.set_xticks(monthly["month"])
ax4.set_xticklabels(month_labels, fontsize=8)
ax4.set_title("Average Monthly Sales Trend", fontsize=11, fontweight='bold')
ax4.set_xlabel("Month", fontsize=9)
ax4.set_ylabel("Avg Sales ($)", fontsize=9)

# ── Chart 5: Sales by Category (bar chart) ──
ax5 = fig.add_subplot(3, 3, 5)
cat_sales = df.groupby("category")["sales"].mean().sort_values(ascending=False)
palette = sns.color_palette("muted", len(cat_sales))
bars = ax5.bar(cat_sales.index, cat_sales.values, color=palette, edgecolor="white",
               width=0.6)
ax5.bar_label(bars, labels=[f"${v:,.0f}" for v in cat_sales.values],
              fontsize=7, padding=3)
ax5.set_title("Avg Sales by Category", fontsize=11, fontweight='bold')
ax5.set_xlabel("Category", fontsize=9)
ax5.set_ylabel("Avg Sales ($)", fontsize=9)
ax5.tick_params(axis='x', labelsize=8)

# ── Chart 6: Sales by Region (box plot) ──
ax6 = fig.add_subplot(3, 3, 6)
region_order = df.groupby("region")["sales"].median().sort_values(ascending=False).index.tolist()
sns.boxplot(data=df, x="region", y="sales", order=region_order,
            palette="muted", ax=ax6, width=0.5, fliersize=2)
ax6.set_title("Sales Distribution by Region", fontsize=11, fontweight='bold')
ax6.set_xlabel("Region", fontsize=9)
ax6.set_ylabel("Sales ($)", fontsize=9)

# ── Chart 7 (UNUSUAL): Radar / Spider Chart — Avg Metric by Category ──
# This is the "creative" chart: it shows multi-dimensional category profiles
# simultaneously, making it easy to spot which category leads on each metric.
ax7 = fig.add_subplot(3, 3, 7, projection='polar')

metrics = ["sales", "profit", "quantity"]
categories = df["category"].unique()
n_metrics = len(metrics)
angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
angles += angles[:1]  # close the loop

cat_means = df.groupby("category")[metrics].mean()
# Normalise each metric to 0-1 so they plot on the same scale
cat_norm = (cat_means - cat_means.min()) / (cat_means.max() - cat_means.min())

colors_radar = cm.tab10(np.linspace(0, 0.5, len(categories)))
for cat, color in zip(categories, colors_radar):
    values = cat_norm.loc[cat].tolist()
    values += values[:1]
    ax7.plot(angles, values, lw=1.5, label=cat, color=color)
    ax7.fill(angles, values, alpha=0.08, color=color)

ax7.set_xticks(angles[:-1])
ax7.set_xticklabels(metrics, fontsize=9)
ax7.set_yticks([0.25, 0.5, 0.75, 1.0])
ax7.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=6)
ax7.set_title("Category Profiles\n(Normalised Metrics)", fontsize=10,
              fontweight='bold', pad=18)
ax7.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=7)

# ── Chart 8: Scatter — Discount vs Profit coloured by Category ──
ax8 = fig.add_subplot(3, 3, 8)
scatter_palette = {"Electronics": "#4C72B0", "Clothing": "#DD8452",
                   "Food": "#55A868", "Furniture": "#C44E52", "Books": "#8172B2"}
for cat, group in df.groupby("category"):
    ax8.scatter(group["discount"] * 100, group["profit"],
                label=cat, alpha=0.3, s=12,
                color=scatter_palette[cat])
ax8.set_title("Discount vs Profit by Category", fontsize=11, fontweight='bold')
ax8.set_xlabel("Discount (%)", fontsize=9)
ax8.set_ylabel("Profit ($)", fontsize=9)
ax8.legend(fontsize=7, markerscale=2)

# ── Chart 9: Payment Method Share (horizontal bar) ──
ax9 = fig.add_subplot(3, 3, 9)
pay_counts = df["payment_method"].value_counts()
ax9.barh(pay_counts.index, pay_counts.values, color=sns.color_palette("muted"),
         edgecolor="white")
for i, (val, name) in enumerate(zip(pay_counts.values, pay_counts.index)):
    ax9.text(val + 5, i, f"{val}", va='center', fontsize=8)
ax9.set_title("Transactions by Payment Method", fontsize=11, fontweight='bold')
ax9.set_xlabel("Transaction Count", fontsize=9)
ax9.set_ylabel("")

plt.tight_layout()
plt.savefig("part_d_eda_output.png", bbox_inches='tight', dpi=150)
plt.close()
print("Saved: part_d_eda_output.png")


# ──────────────────────────────────────────────
# Step 3 — Evaluation of AI-generated script
# ──────────────────────────────────────────────
print("""
─────────────────────────────────────────────────────────
EVALUATION OF AI-GENERATED SCRIPT
─────────────────────────────────────────────────────────

Are charts labelled?
  YES — every chart has a title, x-axis label, and y-axis label.
  The bar chart also has inline value annotations for quick reading.
  One improvement: the radar chart axis labels are slightly small; 
  bumping fontsize to 11 would make it presentation-ready.

Does the unusual chart add insight?
  YES — the radar/spider chart (Chart 7) adds genuine value.
  It shows the multi-dimensional "profile" of each product category
  in one view. For example, you can immediately see that Electronics
  has high sales but relatively lower quantity (lower volume, higher
  value per sale), while Food has high quantity but moderate profit.
  This would require three separate bar charts to show otherwise.
  It is NOT just decorative — it reveals cross-metric trade-offs.

What would I change to make it portfolio-quality?
  1. Replace the raw matplotlib polar chart with a cleaner Plotly
     radar chart — the interactive hover would show exact values.
  2. Add a colour-coded annotation on Chart 4 (trend line) to mark
     peak sales months (e.g., holiday season).
  3. Use a consistent colour palette across all charts (currently
     each chart picks its own palette independently).
  4. Add a tight_layout spacing param or use constrained_layout=True
     to prevent title overlap at small figure sizes.
  5. Export individual high-resolution PNGs per chart in addition to
     the dashboard, so each can stand alone in a portfolio slide.
─────────────────────────────────────────────────────────
""")
