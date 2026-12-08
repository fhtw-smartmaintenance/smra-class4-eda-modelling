"""Helper functions for the Class 4 notebooks (data loading and plots)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import smra_data
from lifelines import KaplanMeierFitter
from plotly.subplots import make_subplots

TOO_FEW = "#d62728"
ENOUGH = "#4c78a8"


def load_drives():
    """LAB-HDFAIL with the decisions of notebook 01 (section 1.7) applied.

    Drives "older" than 10 years (corrupted counters) are removed and the ID column `pid` is dropped.

    Returns:
        DataFrame with one row per drive and a fresh index 0, 1, 2, ...
    """
    raw = smra_data.load("LAB-HDFAIL")
    return raw[raw["time"] <= 3650].drop(columns="pid").reset_index(drop=True)


def dual_panel(df, col, event="event"):
    """Left: distribution of the feature. Right: how it differs between failed and censored units.

    Args:
        df: data with one row per unit.
        col: feature to show (numeric -> histogram + box plots, categorical -> counts + failure share).
        event: name of the event column (1 = failure, 0 = censored).
    """
    status = df[event].map({1: "failure", 0: "censored"})
    if pd.api.types.is_numeric_dtype(df[col]):
        fig = make_subplots(rows=1, cols=2, subplot_titles=(f"{col}: distribution", f"{col} by status"))
        fig.add_trace(go.Histogram(x=df[col], nbinsx=40, name=col), 1, 1)
        for s in ("censored", "failure"):
            fig.add_trace(go.Box(y=df.loc[status == s, col], name=s), 1, 2)
    else:
        counts = df[col].value_counts()
        share = df.groupby(col)[event].mean().reindex(counts.index)
        fig = make_subplots(rows=1, cols=2, subplot_titles=(f"{col}: counts", f"{col}: failure share"))
        fig.add_trace(go.Bar(x=counts.index, y=counts.values), 1, 1)
        fig.add_trace(go.Bar(x=share.index, y=share.values), 1, 2)
    fig.update_layout(height=300, showlegend=False, margin={"t": 40, "b": 20})
    fig.show()


def hierarchy_counts(df, levels, event="event", min_events=10):
    """Units and failures for every node of a hierarchy such as brand -> model.

    A node is marked as too small when it has fewer than `min_events` failures: a hazard ratio
    estimated from so few events is not reliable (rule of thumb: at least about 10 events).

    Args:
        df: data with one row per unit.
        levels: categorical columns from top to bottom, e.g. ["fac_brand", "fac_type"].
        event: name of the event column.
        min_events: minimum number of failures for a reliable group.

    Returns:
        DataFrame with one row per node: id, parent, level, label, units, failures, enough_failures.
    """
    rows = []
    for depth in range(1, len(levels) + 1):
        grouped = df.groupby(levels[:depth], observed=True)[event].agg(units="size", failures="sum").reset_index()
        for _, row in grouped.iterrows():
            keys = [str(row[level]) for level in levels[:depth]]
            rows.append({"id": "/".join(keys), "parent": "/".join(keys[:-1]) or "all", "level": levels[depth - 1],
                         "label": keys[-1], "units": int(row["units"]), "failures": int(row["failures"])})
    nodes = pd.DataFrame(rows)
    nodes["enough_failures"] = nodes["failures"] >= min_events
    return nodes


def show_hierarchy(df, levels, event="event", min_events=10, unit_name="units"):
    """Treemap of a hierarchy (area = number of units); red = fewer than `min_events` failures.

    Args:
        df, levels, event, min_events: as in `hierarchy_counts`.
        unit_name: word for the units in the labels, e.g. "drives".

    Returns:
        Styled table with one row per combination of the levels; small groups in red.
    """
    nodes = hierarchy_counts(df, levels, event, min_events)
    root = {"id": "all", "parent": "", "label": f"all {unit_name}", "units": len(df), "failures": int(df[event].sum())}
    ids = [root["id"], *nodes["id"]]
    colors = [ENOUGH, *np.where(nodes["enough_failures"], ENOUGH, TOO_FEW)]
    fig = go.Figure(go.Treemap(
        ids=ids, parents=[root["parent"], *nodes["parent"]], labels=[root["label"], *nodes["label"]],
        values=[root["units"], *nodes["units"]], branchvalues="total",
        customdata=[root["failures"], *nodes["failures"]], marker={"colors": colors},
        texttemplate="%{label}<br>%{value} " + unit_name + "<br>%{customdata} failures",
        hovertemplate="%{label}<br>%{value} " + unit_name + ", %{customdata} failures<extra></extra>",
    ))
    fig.update_layout(height=550, margin={"t": 40, "l": 10, "r": 10, "b": 10},
                      title=f"{' -> '.join(levels)}: red = fewer than {min_events} failures")
    fig.show()

    leaves = nodes[nodes["level"] == levels[-1]].copy()
    leaves[levels] = leaves["id"].str.split("/", expand=True).to_numpy()
    leaves = leaves.sort_values([*levels[:-1], "units"], ascending=[True] * (len(levels) - 1) + [False])
    table = leaves[[*levels, "units", "failures"]].rename(columns={"units": unit_name}).reset_index(drop=True)
    table["note"] = np.where(leaves["enough_failures"], "", f"< {min_events} failures")
    return table.style.hide(axis="index").apply(
        lambda row: [f"color: {TOO_FEW}; font-weight: bold" if row["note"] else ""] * len(row), axis=1)


def survival_at(df, col, times=(365, 1000), time="time", event="event", unit_name="units"):
    """Effect sizes behind a log-rank test: Kaplan-Meier survival per level at fixed ages, with 95 % CI.

    Args:
        df: data with one row per unit.
        col: categorical column that defines the groups.
        times: ages at which the survival is read off the curves.
        time, event: names of the time and event columns.
        unit_name: column name for the number of units, e.g. "drives".

    Returns:
        Table with units, failures and S(t) [95 % CI] per level.
    """
    rows = []
    for level, g in df.groupby(col):
        km = KaplanMeierFitter().fit(g[time], g[event])
        ci = km.confidence_interval_survival_function_
        row = {col: level, unit_name: len(g), "failures": int(g[event].sum())}
        for t in times:
            lower, upper = ci.loc[:t].iloc[-1]
            row[f"S({t} days)"] = f"{float(km.predict(t)):.3f} [{lower:.3f}, {upper:.3f}]"
        rows.append(row)
    return pd.DataFrame(rows).set_index(col)


def hazard_ratio_plot(model, ax, features, title, missing_note=None, xlim=(0.05, 20)):
    """Hazard ratios with 95 % intervals of a fitted CoxPHFitter, one row per feature in a fixed order.

    Args:
        model: fitted lifelines CoxPHFitter.
        ax: matplotlib axis to draw on.
        features: all feature names in the order of the rows - the same list for every model makes plots comparable.
        title: title of the plot.
        missing_note: text shown in the row of a feature the model does not contain, e.g. {"fac_brand_WDC": "not selected"}.
        xlim: limits of the (logarithmic) x-axis; intervals beyond them are cut at the edge.
    """
    summary = model.summary
    for row, feature in enumerate(features):
        if feature not in summary.index:
            note = (missing_note or {}).get(feature, "not in the model")
            ax.text(1, row, note, ha="center", va="center", fontsize=9, color="grey", style="italic")
            continue
        hr, low, high = summary.loc[feature, ["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%"]]
        color = "#c62828" if low > 1 else "#1f77b4" if high < 1 else "grey"
        ax.plot([max(low, xlim[0]), min(high, xlim[1])], [row, row], color=color, lw=2.5)
        ax.plot(hr, row, "s", color=color, ms=7)
        ax.annotate(f"{hr:.2f}", (min(hr, xlim[1]), row), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=8, color=color)
    ax.axvline(1, color="black", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_yticks(range(len(features)), features)
    ax.set_ylim(len(features) - 0.5, -0.7)
    ax.set_xlabel("hazard ratio (log scale)   red: raises the hazard   blue: lowers it   grey: interval contains 1")
    ax.set_title(title, fontsize=10.5, loc="left")
