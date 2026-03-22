# Day 16 — Data Visualization Take-Home Assignment
**PG Diploma · AI-ML & Agentic AI Engineering · IIT Gandhinagar**
Week 3 · Day 16 · PM Session
Gitlink: https://github.com/shubhamrangdal2001-hash/Assignment_Day16PM.git
---

## Overview
This repository contains the solution for the Day 16 PM session take-home assignment on **Data Visualization with Matplotlib & Seaborn**.

---

## Folder Structure

```
day16-visualization/
│
├── part_a_eda.py          # Part A — Comprehensive EDA on dataset
├── part_b_plotly.py       # Part B — Interactive Plotly Express charts
├── part_c_interview.py    # Part C — Interview answers + plot_numerical_eda()
├── part_d_ai_task.py      # Part D — AI-augmented EDA script + evaluation
│
├── eda_dashboard.png      # Main submission dashboard (7 charts combined)
├── dist_plots.png         # 3 distribution histograms with KDE
├── relationship_plots.png # 2 scatter + regression plots
├── correlation_heatmap.png# Annotated correlation heatmap
├── boxplot_customer_type.png  # Box plot by customer type
├── eda_numerics.png       # Q2 output: per-column 3-panel EDA
├── part_d_eda_output.png  # Part D: 9-chart AI-prompted EDA dashboard
│
├── plotly_histogram.html  # Interactive histogram (Part B)
├── plotly_scatter.html    # Interactive scatter with OLS (Part B)
├── plotly_boxplot.html    # Interactive box plot (Part B)
│
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install matplotlib seaborn scipy plotly pandas numpy
```

### 2. Add dataset
Download `eda_assignment_data.csv` from the LMS and place it in this folder.
Then in each script, replace the synthetic data block with:
```python
df = pd.read_csv("eda_assignment_data.csv")
```

### 3. Run each part
```bash
python part_a_eda.py        # generates PNG charts for Part A
python part_b_plotly.py     # generates HTML interactive charts
python part_c_interview.py  # generates eda_numerics.png (Q2)
python part_d_ai_task.py    # generates Part D dashboard PNG
```

---

## Assignment Parts

| Part | Topic | Weight |
|------|-------|--------|
| A | EDA report — 7 charts with Matplotlib/Seaborn | 40% |
| B | Interactive charts with Plotly Express | 30% |
| C | Interview Q&A + `plot_numerical_eda()` function | 20% |
| D | AI-augmented EDA script + evaluation | 10% |

---

## Key Design Decisions
- All charts use the **Matplotlib OO API** (explicit `fig, ax` objects) — no `plt.plot()` shortcuts.
- `plot_numerical_eda()` in Part C accepts any DataFrame and skips non-numeric columns automatically.
- Part B radar/spider chart is the "unusual" chart — it reveals multi-metric category profiles in a single view.
- Plotly charts are saved as standalone HTML so they work offline without a server.
