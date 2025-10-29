# NexGen Cost Intelligence Platform (Streamlit)

This is a **Streamlit** prototype for **Option 5 — Cost Intelligence Platform**.

## What it does
- Builds a **Spend Cube** (Category × Carrier × Time)
- Computes **Cost-to-Serve** (allocates total cost down to orders by chosen base)
- Detects **anomalies/leaks** with an Isolation Forest
- **Benchmarks lanes** using routes distance and computes cost/km
- Provides **Variance (MoM)** and a **What-If Savings Planner** (renegotiation, fuel, express mix, wastage)

## Files
- `nexgen_cost_intelligence_platform_app.py` — Streamlit app
- `requirements_cost_intel.txt` — Python dependencies

## How to run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements_cost_intel.txt
streamlit run nexgen_cost_intelligence_platform_app.py
```

Place the CSVs in the same folder or upload them via the Streamlit sidebar:
```
cost_breakdown.csv
orders.csv
delivery_performance.csv
routes_distance.csv
vehicle_fleet.csv
warehouse_inventory.csv
customer_feedback.csv
```

## Notes & Next Steps
- Map your actual column names in the app if auto-detection misses any.
- Calibrate shares in the **What-If** model (carrier-linked, fuel-linked, leak share).
- Add **contracted rate cards** to detect **contract leakage** vs. billed amounts.
- Add **ABM** (activity-based cost drivers) for richer cost-to-serve.
- Export Savings Opportunities as CSV/Excel for leadership reviews.
