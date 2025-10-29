
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go

# ML (for anomaly detection)
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="NexGen Cost Intelligence Platform", layout="wide")

st.title("💸 NexGen Cost Intelligence Platform")
st.caption("Option 5 — Identify cost leakages and optimization opportunities with Python + Streamlit")

# ------------------------------
# Helpers
# ------------------------------
def read_csv_safe(path_or_buf):
    try:
        return pd.read_csv(path_or_buf, low_memory=False)
    except Exception:
        try:
            return pd.read_csv(path_or_buf, low_memory=False, encoding="latin-1")
        except Exception:
            return pd.read_csv(path_or_buf, low_memory=False, encoding_errors="ignore")

def find_col(cols, keys):
    for c in cols:
        cl = c.lower()
        if any(k in cl for k in keys):
            return c
    return None

def periodify(df, date_col):
    df = df.copy()
    df["_parsed_date"] = pd.to_datetime(df[date_col], errors="coerce")
    df["_ym"] = df["_parsed_date"].dt.to_period("M").astype(str)
    df["_yq"] = df["_parsed_date"].dt.to_period("Q").astype(str)
    df["_y"]  = df["_parsed_date"].dt.year
    return df

def money_fmt(x):
    try:
        return f"₹{x:,.0f}"
    except Exception:
        return str(x)

# ------------------------------
# Sidebar: Load data
# ------------------------------
st.sidebar.header("Load NexGen datasets")
expected = [
    "cost_breakdown.csv",
    "orders.csv",
    "delivery_performance.csv",
    "routes_distance.csv",
    "vehicle_fleet.csv",
    "warehouse_inventory.csv",
    "customer_feedback.csv",
]
uploads = {name: st.sidebar.file_uploader(f"Upload {name}", type=["csv"], key=f"up_{name}") for name in expected}

data_dir = Path("/mnt/data")
def autoload(name):
    p = data_dir / name
    return read_csv_safe(p) if p.exists() else None

dfs = {}
for name in expected:
    dfs[name] = read_csv_safe(uploads[name]) if uploads[name] is not None else autoload(name)

missing = [k for k,v in dfs.items() if v is None]
if missing:
    st.sidebar.warning(f"Missing: {missing}")

costs = dfs.get("cost_breakdown.csv")
orders = dfs.get("orders.csv")
routes = dfs.get("routes_distance.csv")
fleet  = dfs.get("vehicle_fleet.csv")

# Column detection for costs
if costs is not None:
    cost_date = find_col(costs.columns, ["date","month","billing_period"])
    cost_amt  = find_col(costs.columns, ["amount","cost","expense","value","inr","rs"])
    cost_cat  = find_col(costs.columns, ["category","cost_head","type","gl"])
    carrier   = find_col(costs.columns, ["carrier","partner"])
    lane_o    = find_col(costs.columns, ["origin","from","source"])
    lane_d    = find_col(costs.columns, ["destination","to"])
    wh_col    = find_col(costs.columns, ["warehouse","wh","location"])
else:
    cost_date = cost_amt = cost_cat = carrier = lane_o = lane_d = wh_col = None

# Column detection for orders
if orders is not None:
    order_date = find_col(orders.columns, ["date","order_date","created_at"])
    order_id   = find_col(orders.columns, ["order_id","shipment_id","consignment_id"])
    priority   = find_col(orders.columns, ["priority","service_level","delivery_type"])
    category   = find_col(orders.columns, ["category","product_category"])
    weight     = find_col(orders.columns, ["weight","kg"])
    vol        = find_col(orders.columns, ["volume","cbm","cubic"])
    o_origin   = find_col(orders.columns, ["origin","from","source","pickup_wh"])
    o_dest     = find_col(orders.columns, ["destination","to","dest","drop_city"])
    client     = find_col(orders.columns, ["client","customer","account","enterprise","smb"])
else:
    order_date = order_id = priority = category = weight = vol = o_origin = o_dest = client = None

# Column detection for routes
if routes is not None:
    r_origin  = find_col(routes.columns, ["origin","from","source"])
    r_dest    = find_col(routes.columns, ["destination","to"])
    r_dist    = find_col(routes.columns, ["distance","km","mileage"])
    r_time    = find_col(routes.columns, ["time","tt","hours","mins"])
else:
    r_origin = r_dest = r_dist = r_time = None

# ------------------------------
# Tabs
# ------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview",
    "Spend Cube",
    "Cost-to-Serve",
    "Leak Finder (Anomalies)",
    "Lane Benchmarking & Variance",
    "What-If & Savings Planner",
])

# ------------------------------
# Tab 1: Overview
# ------------------------------
with tab1:
    st.subheader("📊 Data Overview")
    for name, df in dfs.items():
        if df is not None:
            st.write(f"**{name}** — {df.shape[0]} rows × {df.shape[1]} cols")
            st.dataframe(df.head(10), use_container_width=True)
        else:
            st.write(f"**{name}** — not loaded")

    if costs is not None and cost_amt is not None:
        total_cost = pd.to_numeric(costs[cost_amt], errors="coerce").sum()
        st.metric("Total Cost (loaded period)", money_fmt(total_cost))

# ------------------------------
# Tab 2: Spend Cube (Category × Carrier × Time)
# ------------------------------
with tab2:
    st.subheader("🧊 Spend Cube")
    if costs is None or cost_amt is None:
        st.info("Load cost_breakdown.csv with amount column to view spend cube.")
    else:
        c = costs.copy()
        c[cost_amt] = pd.to_numeric(c[cost_amt], errors="coerce")
        if cost_date:
            c = periodify(c, cost_date)

        # Pivot selections
        dim1 = st.selectbox("Row dimension", [x for x in [cost_cat, carrier, wh_col, lane_o, lane_d, "_ym", "_yq", "_y"] if x], index=0)
        dim2 = st.selectbox("Column dimension (optional)", [None] + [x for x in [carrier, cost_cat, wh_col, lane_o, lane_d, "_ym", "_yq", "_y"] if x], index=1)
        value = cost_amt

        if dim2:
            pivot = c.pivot_table(index=dim1, columns=dim2, values=value, aggfunc="sum", fill_value=0)
        else:
            pivot = c.groupby(dim1)[value].sum().to_frame()

        st.dataframe(pivot, use_container_width=True)

        # Top categories chart
        if cost_cat:
            top_cat = c.groupby(cost_cat)[cost_amt].sum().reset_index().sort_values(cost_amt, ascending=False).head(15)
            fig = px.bar(top_cat, x=cost_cat, y=cost_amt, title="Top Cost Categories")
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------
# Tab 3: Cost-to-Serve (allocate costs to orders)
# ------------------------------
with tab3:
    st.subheader("📦 Cost-to-Serve")
    st.caption("Allocate total cost down to orders/lanes using simple allocation rules.")

    if costs is None or orders is None or cost_amt is None or order_id is None:
        st.info("Need cost_breakdown.csv and orders.csv with amount and order keys.")
    else:
        o = orders.copy()
        c = costs.copy()
        c[cost_amt] = pd.to_numeric(c[cost_amt], errors="coerce")

        # Choose allocation base
        base_choice = st.selectbox("Allocation base", ["count of orders", "weight", "volume"], index=0)
        if base_choice == "weight" and weight is None:
            st.warning("Weight column not detected; falling back to count.")
            base_choice = "count of orders"
        if base_choice == "volume" and vol is None:
            st.warning("Volume column not detected; falling back to count.")
            base_choice = "count of orders"

        # Define grouping (by month and lane if available)
        if order_date:
            o = periodify(o, order_date)
        group_keys = []
        if o_origin and o_dest:
            group_keys += [o_origin, o_dest]
        if priority:
            group_keys.append(priority)
        if "_ym" in o.columns:
            group_keys.append("_ym")

        if not group_keys:
            group_keys = [order_id]

        # Compute allocation base per group
        o["_alloc_base"] = 1.0
        if base_choice == "weight" and weight:
            o["_alloc_base"] = pd.to_numeric(o[weight], errors="coerce")
        elif base_choice == "volume" and vol:
            o["_alloc_base"] = pd.to_numeric(o[vol], errors="coerce")

        base_by_group = o.groupby(group_keys)["_alloc_base"].sum().rename("group_base").reset_index()

        # Map costs to similar group (if dates present, map by month; else global)
        if cost_date:
            c = periodify(c, cost_date)
            # Try aligning on _ym if exists in both
            if "_ym" in c.columns and "_ym" in o.columns:
                c_group = c.groupby(["_ym"])[cost_amt].sum().rename("group_cost").reset_index()
                alloc = o.merge(base_by_group, on=group_keys, how="left")
                alloc = alloc.merge(c_group, on=["_ym"], how="left")
            else:
                c_group = c[[cost_amt]].sum().to_frame(name="group_cost").T
                alloc = o.merge(base_by_group, on=group_keys, how="left")
                alloc["group_cost"] = float(c_group["group_cost"]) if "group_cost" in c_group else c[cost_amt].sum()
        else:
            c_group = c[[cost_amt]].sum().to_frame(name="group_cost").T
            alloc = o.merge(base_by_group, on=group_keys, how="left")
            alloc["group_cost"] = float(c_group["group_cost"]) if "group_cost" in c_group else c[cost_amt].sum()

        # Allocate
        alloc["alloc_cost"] = alloc["group_cost"] * (alloc["_alloc_base"] / alloc["group_base"].replace(0, np.nan))
        alloc["cts_per_order"] = alloc["alloc_cost"]  # one row per order
        # Enrich with distance if lanes available
        if routes is not None and o_origin and o_dest:
            r = routes.copy()
            r_dist = None
            for k in ["distance","km","mileage"]:
                r_dist = r_dist or find_col(r.columns, [k])
            if r_dist:
                if "_ym" in alloc.columns and "_ym" in r.columns:
                    pass  # likely no date in routes
                alloc = alloc.merge(r[[r_origin, r_dest, r_dist]].drop_duplicates(), left_on=[o_origin, o_dest], right_on=[r_origin, r_dest], how="left")

        # Show results
        show_cols = [order_id, "cts_per_order"]
        for extra in [priority, category, o_origin, o_dest, "_ym"]:
            if extra and extra in alloc.columns and extra not in show_cols:
                show_cols.append(extra)
        if "distance" in alloc.columns:
            show_cols.append("distance")
        st.dataframe(alloc[show_cols].head(25), use_container_width=True)

        # Aggregates
        agg_keys = [k for k in [priority, category, o_origin, o_dest, "_ym"] if k in alloc.columns]
        if agg_keys:
            cts_agg = alloc.groupby(agg_keys)["cts_per_order"].mean().reset_index().sort_values("cts_per_order", ascending=False).head(25)
            fig = px.bar(cts_agg, x="cts_per_order", y=agg_keys[0], color=agg_keys[1] if len(agg_keys)>1 else None, orientation="h", title="Highest Cost-to-Serve (average per order)")
            st.plotly_chart(fig, use_container_width=True)

        # Download
        csv = alloc[show_cols].to_csv(index=False)
        st.download_button("Download Cost-to-Serve (per order)", data=csv, file_name="cost_to_serve_per_order.csv", mime="text/csv")

# ------------------------------
# Tab 4: Leak Finder (Anomalies)
# ------------------------------
with tab4:
    st.subheader("🕵️ Leak Finder — Anomaly Detection")
    if costs is None or cost_amt is None:
        st.info("Load cost_breakdown.csv to detect anomalies.")
    else:
        c = costs.copy()
        c[cost_amt] = pd.to_numeric(c[cost_amt], errors="coerce")
        if cost_date:
            c = periodify(c, cost_date)

        group_cols = [x for x in [cost_cat, carrier, wh_col, lane_o, lane_d, "_ym"] if x]
        if not group_cols:
            st.warning("Not enough grouping columns detected. Showing raw anomalies on amounts.")
            vals = c[[cost_amt]].dropna()
            model = IsolationForest(n_estimators=200, contamination=0.03, random_state=42)
            c["anomaly_score"] = np.nan
            if not vals.empty:
                model.fit(vals)
                c.loc[vals.index, "anomaly_score"] = model.decision_function(vals)
                c["is_anomaly"] = (c["anomaly_score"] < np.quantile(c["anomaly_score"].dropna(), 0.03)).astype(int)
            st.dataframe(c.sort_values("anomaly_score").head(25), use_container_width=True)
        else:
            # Aggregate to group level and detect
            g = c.groupby(group_cols)[cost_amt].sum().rename("spend").reset_index()
            vals = g[["spend"]].fillna(0.0)
            model = IsolationForest(n_estimators=300, contamination=0.05, random_state=42)
            model.fit(vals)
            g["anomaly_score"] = model.decision_function(vals)
            g["is_anomaly"] = (g["anomaly_score"] < np.quantile(g["anomaly_score"], 0.05)).astype(int)

            st.write("Anomalous groups (lowest scores first):")
            out = g.sort_values("anomaly_score").head(30)
            st.dataframe(out, use_container_width=True)

            # Bar of top anomalies
            fig = px.bar(out, x="spend", y=group_cols[0], color="is_anomaly", orientation="h", title="Top Anomalies by Spend")
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------
# Tab 5: Lane Benchmarking & Variance
# ------------------------------
with tab5:
    st.subheader("🛣️ Lane Benchmarking & Variance Analysis")
    if costs is None or routes is None or cost_amt is None or r_origin is None or r_dest is None:
        st.info("Need cost_breakdown + routes_distance with origin/destination.")
    else:
        c = costs.copy()
        c[cost_amt] = pd.to_numeric(c[cost_amt], errors="coerce")
        if cost_date:
            c = periodify(c, cost_date)

        # Lane spend
        lane_cols = [x for x in [lane_o, lane_d] if x]
        lane_spend = c.groupby(lane_cols)[cost_amt].sum().rename("lane_spend").reset_index()

        # Join routes for distance
        r = routes[[r_origin, r_dest, r_dist]].drop_duplicates()
        lane = lane_spend.merge(r, left_on=[lane_o, lane_d], right_on=[r_origin, r_dest], how="left")
        lane["cost_per_km"] = lane["lane_spend"] / lane[r_dist].replace(0, np.nan)

        st.write("Lane benchmarking (cost per km):")
        st.dataframe(lane.sort_values("cost_per_km", ascending=False).head(25), use_container_width=True)

        # Variance across time (MoM) if possible
        if cost_date:
            c2 = c.groupby(["_ym"] + lane_cols)[cost_amt].sum().rename("spend").reset_index()
            c2["prev_spend"] = c2.groupby(lane_cols)["spend"].shift(1)
            c2["mom_variance"] = c2["spend"] - c2["prev_spend"]
            st.write("Month-on-Month lane variance (top changes):")
            st.dataframe(c2.sort_values("mom_variance", ascending=False).head(25), use_container_width=True)

# ------------------------------
# Tab 6: What-If & Savings Planner
# ------------------------------
with tab6:
    st.subheader("📈 What-If & Savings Planner")
    if costs is None or cost_amt is None:
        st.info("Load cost_breakdown.csv to simulate savings.")
    else:
        c = costs.copy()
        c[cost_amt] = pd.to_numeric(c[cost_amt], errors="coerce")
        if cost_date:
            c = periodify(c, cost_date)
        total_cost = c[cost_amt].sum()
        st.metric("Baseline Total Cost", money_fmt(total_cost))

        st.markdown("**Scenario parameters**")
        reneg_pct = st.slider("Carrier renegotiation savings (%)", 0, 30, 8)
        fuel_shock = st.slider("Fuel price change (%)", -20, 50, 0)
        express_mix_delta = st.slider("Change in Express share (pp)", -20, 20, 0)
        waste_cut = st.slider("Reduce anomalies / wastage (%)", 0, 25, 5)

        # Simple heuristic scenario model
        # Assume: reneg applies to carrier-linked spend (if carrier col exists); else global portion 60%
        if carrier and carrier in c.columns:
            carrier_spend = c.groupby(carrier)[cost_amt].sum().sum()
        else:
            carrier_spend = total_cost * 0.6

        # Assume fuel-linked share 35%
        fuel_linked = total_cost * 0.35
        # Express mix delta: each +1pp express raises cost by 0.4%, but can reduce penalties elsewhere; here we model pure cost impact
        express_impact = total_cost * (0.004 * express_mix_delta)
        # Wastage cut on anomalous share (assume 10% of spend is "leaky")
        leak_share = 0.10
        waste_base = total_cost * leak_share

        savings = 0
        savings += carrier_spend * (reneg_pct / 100.0)
        savings += waste_base * (waste_cut / 100.0)
        delta_cost = express_impact + fuel_linked * (fuel_shock / 100.0) - savings

        new_total = total_cost + delta_cost
        st.metric("Projected Total Cost", money_fmt(new_total), delta=money_fmt(new_total - total_cost))

        # Waterfall
        steps = [
            ("Baseline", total_cost),
            (f"Renegotiation -{reneg_pct}%", -carrier_spend * (reneg_pct/100.0)),
            (f"Fuel {fuel_shock:+d}%", fuel_linked * (fuel_shock/100.0)),
            (f"Express mix {express_mix_delta:+d}pp", express_impact),
            (f"Wastage cut -{waste_cut}%", -waste_base * (waste_cut/100.0)),
        ]
        running = total_cost
        x, y = [], []
        for name, step in steps:
            x.append(name)
            y.append(step)

        fig = go.Figure(go.Waterfall(
            name = "Cost",
            orientation = "v",
            measure = ["absolute","relative","relative","relative","relative"],
            x = x,
            textposition = "outside",
            y = [total_cost, steps[1][1], steps[2][1], steps[3][1], steps[4][1]],
            connector = {"line":{"width":1}}
        ))
        fig.update_layout(title="Scenario Waterfall", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        st.caption("Tip: Calibrate shares (carrier-linked, fuel-linked, leak share) with your GL mapping for accuracy.")
