"""Shared, responsive Plotly figures; source values remain unchanged."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import fmt_label
from esc.classification.prompts import STRATEGY_DISPLAY_NAMES

BLUE, ORANGE, TEAL, GRAY = "#005FCC", "#C2410C", "#167C80", "#64748B"
PAIR_HEIGHT = 460


def style(fig, title, x="", y="", height=PAIR_HEIGHT):
    fig.update_layout(
        title=dict(text=title, x=.5, xanchor="center", font=dict(size=17, color="#172B40")),
        height=height, autosize=True, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color="#263747", size=12),
        margin=dict(l=65, r=28, t=66, b=55),
        legend=dict(orientation="h", y=1.02, x=0),
    )
    fig.update_xaxes(title_text=x, gridcolor="#E5E9EF", automargin=True, zeroline=False)
    fig.update_yaxes(title_text=y, gridcolor="#E5E9EF", automargin=True, zeroline=False)
    return fig


def show(fig, key):
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False, "responsive": True})


def prompts(results):
    d = results.sort_values("top1_accuracy")
    labels = d.strategy.map(STRATEGY_DISPLAY_NAMES)
    colors = [TEAL if s == results.iloc[0].strategy else
              GRAY if s == "class_only" else BLUE for s in d.strategy]
    fig = go.Figure(go.Bar(x=d.top1_accuracy * 100, y=labels, orientation="h",
                           marker_color=colors, text=[f"{v:.2%}" for v in d.top1_accuracy],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 110], ticksuffix="%")
    return style(fig, "Prompt strategy performance", "Top-1 accuracy")


def topk(data):
    fig = go.Figure(go.Scatter(x=list(range(1, len(data)+1)), y=data["Accuracy (%)"],
                               mode="lines+markers", line=dict(color=TEAL, width=3),
                               marker=dict(size=8), hovertemplate="Top-%{x}: %{y:.2f}%<extra></extra>"))
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=[89, 101], ticksuffix="%")
    return style(fig, "Top-k accuracy", "k", "Accuracy")


def classes(data, title="Accuracy by sound class", height=PAIR_HEIGHT):
    d = data.sort_values(["accuracy_percent", "true_class"])
    fig = go.Figure(go.Bar(x=d.accuracy_percent, y=d.true_class.map(fmt_label),
                           orientation="h", marker_color=[ORANGE if v < 80 else BLUE for v in d.accuracy_percent],
                           hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 105], ticksuffix="%")
    return style(fig, title, "Accuracy", height=height)


def margins(predictions):
    fig = go.Figure()
    for flag, color, name in [(True, BLUE, "Correct"), (False, ORANGE, "Incorrect")]:
        fig.add_trace(go.Histogram(x=predictions.loc[predictions.correct.eq(flag), "margin"],
                                   name=name, marker_color=color, opacity=.7,
                                   xbins=dict(start=0, end=max(.4, float(predictions.margin.max())+.01), size=.01)))
    fig.update_layout(barmode="overlay")
    return style(fig, "Similarity margin by outcome", "Top-1 − Top-2 similarity", "Clips")


def confusion(predictions):
    labels = sorted(predictions.true_class.unique())
    matrix = pd.crosstab(predictions.true_class, predictions.predicted_class).reindex(
        index=labels, columns=labels, fill_value=0)
    fig = go.Figure(go.Heatmap(z=matrix.to_numpy(), x=[fmt_label(x) for x in labels],
                               y=[fmt_label(x) for x in labels], colorscale="Blues", zmin=0,
                               hovertemplate="True: %{y}<br>Predicted: %{x}<br>Clips: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=9))
    fig.update_xaxes(tickangle=-60, tickfont=dict(size=9))
    return style(fig, "Confusion matrix", "Predicted class", "True class", 870)


def correlation(data, column, label, r):
    fig = go.Figure(go.Scatter(x=data[column], y=data.accuracy_percent, mode="markers",
                               text=data.true_class.map(fmt_label),
                               marker=dict(color=BLUE, size=8, opacity=.75),
                               hovertemplate="%{text}<br>%{x:.2f}<br>Accuracy: %{y:.2f}%<extra></extra>"))
    fig.update_yaxes(range=[0, 105], ticksuffix="%")
    return style(fig, f"{label} · Pearson r = {r:.3f}", label, "Accuracy")


def ranked(row):
    labels = [fmt_label(row[f"top{k}_class"]) for k in range(1, 11)]
    scores = [float(row[f"top{k}_similarity"]) for k in range(1, 11)]
    fig = go.Figure(go.Bar(x=scores[::-1], y=labels[::-1], orientation="h",
                           marker_color=[TEAL if s == 0 else BLUE for s in range(9, -1, -1)],
                           hovertemplate="%{y}: %{x:.6f}<extra></extra>"))
    return style(fig, "Top-10 predictions", "Cosine similarity")


def runtime(results):
    d = results.sort_values("total_runtime_seconds")
    fig = go.Figure(go.Bar(x=d.total_runtime_seconds / 60,
                           y=d.strategy.map(STRATEGY_DISPLAY_NAMES), orientation="h",
                           marker_color=BLUE, hovertemplate="%{y}: %{x:.2f} min<extra></extra>"))
    return style(fig, "Recorded runtime by prompt", "Minutes")
