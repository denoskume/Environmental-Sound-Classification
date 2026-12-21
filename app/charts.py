"""Shared Plotly figures and responsive chart conventions for the ESC dashboard."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import fmt_label
from esc.classification.prompts import STRATEGY_DISPLAY_NAMES

BLUE, ORANGE, TEAL, GRAY = "#005FCC", "#C2410C", "#167C80", "#64748B"
PAIR_HEIGHT = 460


def style(fig, title, x="", y="", height=PAIR_HEIGHT) -> go.Figure:
    """Apply consistent titles, axes, margins and chart height.

    Parameters
    ----------
    fig : Figure
        Plotly figure to style or display.
    title : str
        Heading shown above the content.
    x : str
        Horizontal axis title.
    y : str
        Vertical axis title.
    height : int
        Display height in pixels.

    Returns
    -------
    Figure
        The supplied figure with updated axes, title and margins.
    """
    fig.update_layout(
        title=dict(text=title, x=.5, xanchor="center", font=dict(size=17, color="#172B40")),
        height=height, autosize=True, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color="#263747", size=12),
        margin=dict(l=65, r=28, t=66, b=85),
        legend=dict(orientation="h", y=-.18, x=0),
    )
    fig.update_xaxes(title_text=x, gridcolor="#E5E9EF", automargin=True, zeroline=False)
    fig.update_yaxes(title_text=y, gridcolor="#E5E9EF", automargin=True, zeroline=False)
    return fig


def show(fig, key) -> None:
    """Render the figure at the available container width.

    Parameters
    ----------
    fig : Figure
        Plotly figure to style or display.
    key : str
        Unique Streamlit widget identifier.
    """
    st.plotly_chart(fig, width="stretch", theme=None, key=key,
                    config={"displayModeBar": False, "responsive": True})


def prompts(results) -> go.Figure:
    """Plot ranked prompt accuracy and distinguish the baseline and best strategy.

    Parameters
    ----------
    results : DataFrame
        Top-1 accuracy by prompt strategy.

    Returns
    -------
    Figure
        Ranked Top-1 bars highlighting the class-only and winning prompts.
    """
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


def topk(data) -> go.Figure:
    """Plot cumulative recognition accuracy at each rank.

    Parameters
    ----------
    data : DataFrame
        Cumulative recognition rates by retrieval depth.

    Returns
    -------
    Figure
        Cumulative accuracy curve with retrieval depth on the horizontal
        axis.
    """
    fig = go.Figure(go.Scatter(x=list(range(1, len(data)+1)), y=data["Accuracy (%)"],
                               mode="lines+markers", line=dict(color=TEAL, width=3),
                               marker=dict(size=8), hovertemplate="Top-%{x}: %{y:.2f}%<extra></extra>"))
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(range=[89, 101], ticksuffix="%")
    return style(fig, "Top-k accuracy", "k", "Accuracy")


def classes(data, title="Accuracy by sound class", height=PAIR_HEIGHT) -> go.Figure:
    """Display class-level recall in a horizontal bar chart.

    Parameters
    ----------
    data : DataFrame
        Per-class recall and class labels.
    title : str
        Heading shown above the content.
    height : int
        Display height in pixels.

    Returns
    -------
    Figure
        Horizontal bars ordered by class recall.
    """
    d = data.sort_values(["accuracy_percent", "true_class"])
    fig = go.Figure(go.Bar(x=d.accuracy_percent, y=d.true_class.map(fmt_label),
                           orientation="h", marker_color=[ORANGE if v < 80 else BLUE for v in d.accuracy_percent],
                           hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig.update_xaxes(range=[0, 105], ticksuffix="%")
    return style(fig, title, "Accuracy", height=height)


def margins(predictions) -> go.Figure:
    """Compare normalized margin distributions for correct and incorrect decisions.

    Parameters
    ----------
    predictions : DataFrame
        One row per recording with true and predicted labels and ranked scores.

    Returns
    -------
    Figure
        Within-group margin fractions for correct and incorrect decisions.
    """
    fig = go.Figure()
    for flag, color, name in [(True, BLUE, "Correct"), (False, ORANGE, "Incorrect")]:
        fig.add_trace(go.Histogram(x=predictions.loc[predictions.correct.eq(flag), "margin"],
                                   name=name, marker_color=color, opacity=.65, histnorm="probability",
                                   xbins=dict(start=0, end=max(.4, float(predictions.margin.max())+.01), size=.01)))
    fig.update_layout(barmode="overlay")
    return style(fig, "Similarity margin by outcome", "Top-1 − Top-2 similarity", "Fraction within outcome")


def confusion(predictions, errors_only=False) -> go.Figure:
    """Render the class confusion matrix, optionally excluding correct predictions.

    Parameters
    ----------
    predictions : DataFrame
        One row per recording with true and predicted labels and ranked scores.
    errors_only : bool
        Exclude correct predictions from the matrix when True.

    Returns
    -------
    Figure
        True labels on rows and predicted labels on columns.
    """
    labels = sorted(predictions.true_class.unique())
    matrix = pd.crosstab(predictions.true_class, predictions.predicted_class).reindex(
        index=labels, columns=labels, fill_value=0)
    if errors_only:
        for label in labels:
            matrix.loc[label, label] = 0
    fig = go.Figure(go.Heatmap(z=matrix.to_numpy(), x=[fmt_label(x) for x in labels],
                               y=[fmt_label(x) for x in labels], colorscale="Blues", zmin=0,
                               hovertemplate="True: %{y}<br>Predicted: %{x}<br>Clips: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=9))
    fig.update_xaxes(tickangle=-60, tickfont=dict(size=9))
    return style(fig, "Confusion matrix — errors only" if errors_only else "Confusion matrix", "Predicted class", "True class", 870)


def correlation(data, column, label, r) -> go.Figure:
    """Show one AudioSet variable against class-level accuracy.

    Parameters
    ----------
    data : DataFrame
        Class accuracy joined with AudioSet metadata.
    column : str
        Metadata column used on the horizontal axis.
    label : str
        Human-readable name for the metadata variable.
    r : float
        Pearson correlation coefficient for the plotted observations.

    Returns
    -------
    Figure
        Class accuracy versus the selected metadata variable with Pearson r
        in the title.
    """
    fig = go.Figure(go.Scatter(x=data[column], y=data.accuracy_percent, mode="markers",
                               text=data.true_class.map(fmt_label),
                               marker=dict(color=BLUE, size=8, opacity=.75),
                               hovertemplate="%{text}<br>%{x:.2f}<br>Accuracy: %{y:.2f}%<extra></extra>"))
    fig.update_yaxes(range=[0, 105], ticksuffix="%")
    return style(fig, f"{label} · Pearson r = {r:.3f}", label, "Accuracy")


def ranked(row) -> go.Figure:
    """Display the ten cosine similarities of a selected recording.

    Parameters
    ----------
    row : Series
        Ranked class labels and cosine scores for one recording.

    Returns
    -------
    Figure
        Top-10 labels and cosine similarities for the selected clip.
    """
    labels = [fmt_label(row[f"top{k}_class"]) for k in range(1, 11)]
    scores = [float(row[f"top{k}_similarity"]) for k in range(1, 11)]
    fig = go.Figure(go.Bar(x=scores[::-1], y=labels[::-1], orientation="h",
                           marker_color=[TEAL if s == 0 else BLUE for s in range(9, -1, -1)],
                           hovertemplate="%{y}: %{x:.6f}<extra></extra>"))
    return style(fig, "Top-10 predictions", "Cosine similarity")


def runtime(results) -> go.Figure:
    """Plot measured per-prompt runtimes in minutes.

    Parameters
    ----------
    results : DataFrame
        Elapsed inference time by strategy.

    Returns
    -------
    Figure
        Observed minutes for each prompt strategy.
    """
    d = results.sort_values("total_runtime_seconds")
    fig = go.Figure(go.Bar(x=d.total_runtime_seconds / 60,
                           y=d.strategy.map(STRATEGY_DISPLAY_NAMES), orientation="h",
                           marker_color=BLUE, hovertemplate="%{y}: %{x:.2f} min<extra></extra>"))
    return style(fig, "Recorded runtime by prompt", "Minutes")


def group_bars(data, key, title) -> go.Figure:
    """Plot grouped accuracy with sample counts available on hover.

    Parameters
    ----------
    data : DataFrame
        Grouped recognition rates and sample counts.
    key : str
        Column identifying each group.
    title : str
        Heading shown above the content.

    Returns
    -------
    Figure
        Group accuracy with recording counts available on hover.
    """
    fig = go.Figure(go.Bar(x=data.accuracy * 100, y=data[key].astype(str),
        orientation="h", marker_color=BLUE, text=[f"{v:.2%}" for v in data.accuracy],
        textposition="outside", customdata=data[["correct", "samples"]].to_numpy(),
        hovertemplate="%{y}: %{x:.2f}%<br>%{customdata[0]}/%{customdata[1]} clips<extra></extra>"))
    fig.update_xaxes(range=[0, 112], ticksuffix="%")
    return style(fig, title, "Accuracy")


def counts(data, key, title) -> go.Figure:
    """Display the number of recordings per metadata group.

    Parameters
    ----------
    data : DataFrame
        Recording counts by group.
    key : str
        Column identifying the groups.
    title : str
        Heading shown above the content.

    Returns
    -------
    Figure
        Number of clips in each metadata group.
    """
    fig = go.Figure(go.Bar(x=data[key].astype(str), y=data.samples,
                           marker_color=BLUE, text=data.samples, textposition="outside"))
    fig.update_yaxes(range=[0, max(data.samples) * 1.18])
    return style(fig, title, "", "Audio clips")


def ranks(data) -> go.Figure:
    """Show true-class retrieval ranks among incorrect Top-1 decisions.

    Parameters
    ----------
    data : DataFrame
        Retrieval rank counts for the true labels.

    Returns
    -------
    Figure
        True-label rank counts among Top-1 errors.
    """
    d = data.iloc[1:]
    fig = go.Figure(go.Bar(x=d["rank"], y=d.clips, marker_color=[BLUE]*9+[ORANGE],
                           customdata=d.percent, text=d.clips, textposition="outside",
                           hovertemplate="Rank %{x}<br>%{y} clips (%{customdata:.2f}% of dataset)<extra></extra>"))
    fig.update_xaxes(type="category")
    fig.update_yaxes(range=[0, max(1, d.clips.max()) * 1.18])
    return style(fig, "True-class rank among Top-1 errors", "Rank", "Audio clips")


def errors(data) -> go.Figure:
    """Display the most frequent true-to-predicted error pairs.

    Parameters
    ----------
    data : DataFrame
        Misclassified label pairs with recording counts.

    Returns
    -------
    Figure
        Most frequent directed class confusions by clip count.
    """
    d = data.head(12).iloc[::-1]
    labels = d.true_class.map(fmt_label) + " → " + d.predicted_class.map(fmt_label)
    fig = go.Figure(go.Bar(x=d.clips, y=labels, orientation="h",
                           marker_color=ORANGE, text=d.clips, textposition="outside"))
    fig.update_xaxes(range=[0, max(1, d.clips.max()) * 1.2])
    return style(fig, "Most frequent classification errors", "Audio clips", height=520)


def pr_metrics(data) -> go.Figure:
    """Compare precision, recall and F1 for the lowest-F1 classes.

    Parameters
    ----------
    data : DataFrame
        Per-class precision, recall and F1 scores.

    Returns
    -------
    Figure
        Precision, recall and F1 for the lowest-scoring classes.
    """
    d = data.sort_values("f1").head(12).iloc[::-1]
    fig = go.Figure()
    for col, color in [("precision", BLUE), ("recall", ORANGE), ("f1", TEAL)]:
        fig.add_trace(go.Bar(x=d[col] * 100, y=d["class"].map(fmt_label),
                             name=col.title(), orientation="h", marker_color=color))
    fig.update_layout(barmode="group")
    fig.update_xaxes(range=[0, 105], ticksuffix="%")
    return style(fig, "Precision, recall and F1 — lowest F1 classes", "Score", height=520)


def selective(data) -> go.Figure:
    """Plot observed accuracy against retained coverage at margin thresholds.

    Parameters
    ----------
    data : DataFrame
        Coverage and accuracy at each similarity margin threshold.

    Returns
    -------
    Figure
        Observed accuracy as a function of the retained fraction of clips.
    """
    fig = go.Figure(go.Scatter(x=data.coverage * 100, y=data.accuracy * 100,
                               mode="lines", line=dict(color=TEAL, width=3),
                               customdata=data.threshold,
                               hovertemplate="Coverage %{x:.1f}%<br>Accuracy %{y:.2f}%<br>Margin ≥ %{customdata:.4f}<extra></extra>"))
    fig.update_xaxes(range=[0, 101], ticksuffix="%")
    fig.update_yaxes(range=[0, 101], ticksuffix="%")
    return style(fig, "Accuracy vs retained coverage", "Coverage", "Accuracy")


def gains(results) -> go.Figure:
    """Show each prompt's accuracy difference from the class-only baseline.

    Parameters
    ----------
    results : DataFrame
        Prompt accuracies including the class-only baseline.

    Returns
    -------
    Figure
        Top-1 differences in percentage points relative to class_only.
    """
    baseline = results.loc[results.strategy.eq("class_only"), "top1_accuracy"].iloc[0]
    d = results.sort_values("top1_accuracy")
    delta = (d.top1_accuracy - baseline) * 100
    fig = go.Figure(go.Bar(x=delta, y=d.strategy.map(STRATEGY_DISPLAY_NAMES),
                           orientation="h", marker_color=[TEAL if v>0 else ORANGE if v<0 else GRAY for v in delta],
                           text=[f"{v:+.2f}" for v in delta], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[min(-3, float(delta.min())-1), max(10, float(delta.max())+1)])
    return style(fig, "Gain relative to class-only prompt", "Percentage points")


def timing_breakdown(timing) -> go.Figure:
    """Separate measured audio encoding time from remaining benchmark time.

    Parameters
    ----------
    timing : dict
        Measured timing breakdown for the cached run.

    Returns
    -------
    Figure
        Audio encoding and remaining benchmark time in seconds.
    """
    audio = timing["audio_encoding_seconds"]
    rest = timing["benchmark_seconds"] - audio
    fig = go.Figure(go.Bar(x=["Audio encoding", "Text encoding & matching / overhead"],
                           y=[audio, rest], marker_color=[BLUE, TEAL],
                           text=[f"{audio:.1f} s", f"{rest:.1f} s"], textposition="outside"))
    fig.update_yaxes(range=[0, audio * 1.2])
    return style(fig, "Cached benchmark — time breakdown", "", "Seconds")


def precision_recall(data) -> go.Figure:
    """Plot precision and recall for every class, with F1 encoded by color.

    Parameters
    ----------
    data : DataFrame
        Per-class precision, recall and F1 scores.

    Returns
    -------
    Figure
        Class-level precision and recall with F1 encoded by color.
    """
    fig = go.Figure(go.Scatter(x=data.precision * 100, y=data.recall * 100,
                               text=data["class"].map(fmt_label), customdata=data.f1 * 100,
                               mode="markers", marker=dict(color=data.f1 * 100, colorscale="Viridis",
                               cmin=0, cmax=100, size=9, line=dict(color="white", width=.5),
                               colorbar=dict(title="F1 (%)")),
                               hovertemplate="%{text}<br>Precision: %{x:.2f}%<br>Recall: %{y:.2f}%<br>F1: %{customdata:.2f}%<extra></extra>"))
    fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, line=dict(color=GRAY, dash="dot"))
    fig.update_xaxes(range=[0, 105], ticksuffix="%")
    fig.update_yaxes(range=[0, 105], ticksuffix="%")
    return style(fig, "Precision vs recall — all 50 classes", "Precision", "Recall")


def live_sensitivity(selected: pd.DataFrame, names: dict) -> tuple[go.Figure, go.Figure, pd.DataFrame]:
    """Build aligned live comparison charts from measured class similarities.

    Parameters
    ----------
    selected : DataFrame
        Ranked similarities for one clip across the selected templates.
    names : dict
        Display names keyed by strategy identifier.

    Returns
    -------
    tuple
        Similarity matrix figure, bar chart and winning classes by prompt.

    Notes
    -----
    Prompt identifiers keep both axes compact even with fifteen templates.
    Full prompt names and class labels remain available in hover and the table.
    The heatmap uses a symmetric cosine scale for positive and negative scores.
    """
    codes = {key: f"P{i:02d}" for i, key in enumerate(names, 1)}
    # Keep class names readable without rotating tick labels.
    ordered = selected.groupby("predicted_class").similarity.max().sort_values(
        ascending=False, kind="stable").index[:10]
    heat = selected.pivot(index="predicted_class", columns="strategy", values="similarity")
    heat = heat.reindex(index=ordered, columns=list(names))
    full_labels = [str(label).replace("_", " ") for label in heat.index]
    short_labels = [label if len(label) <= 16 else label[:10]+"…"+label[-5:] for label in full_labels]
    # Distinguish labels with identical shortened forms without hiding their full names.
    if len(set(short_labels)) != len(short_labels):
        short_labels = [f"{i+1:02d} · {label[:11]}…" if len(label)>11 else f"{i+1:02d} · {label}"
                        for i, label in enumerate(full_labels)]
    ids = list(codes.values())
    rows = list(range(len(full_labels)))
    limit = max(.01, float(selected.similarity.abs().max()))
    hover = [[f"{names[key]}<br>{label}" for key in names] for label in full_labels]
    matrix = go.Figure(go.Heatmap(
        z=heat.to_numpy(), x=ids, y=rows, customdata=hover,
        colorscale=[[0, "#B45309"], [.5, "#F3F4F6"], [1, "#167C80"]],
        zmin=-limit, zmax=limit, xgap=2, ygap=2,
        colorbar=dict(title=dict(text="Cosine", side="top"), thickness=10, len=.82,
                      x=1.02, tickfont=dict(size=10), tickformat=".2f", nticks=5),
        hovertemplate="%{customdata}<br>Cosine: %{z:.4f}<extra></extra>"))
    matrix = style(matrix, "Prompt × class similarity", "Prompt ID", "")
    matrix.update_layout(margin=dict(l=108, r=60, t=68, b=70))
    matrix.update_xaxes(tickangle=0, tickfont=dict(size=10), title_standoff=14,
                        showgrid=False, tickmode="array", tickvals=ids,
                        ticktext=[code if len(ids)<=5 or i % ((len(ids)+4)//5)==0 else "" for i, code in enumerate(ids)])
    matrix.update_yaxes(tickmode="array", tickvals=rows, ticktext=short_labels,
                        tickangle=0, tickfont=dict(size=10), autorange="reversed",
                        showgrid=False)
    winners = selected[selected["rank"].eq(1)].set_index("strategy").reindex(list(names)).reset_index()
    second = selected[selected["rank"].eq(2)].set_index("strategy").similarity
    winners["Margin"] = winners.similarity - winners.strategy.map(second)
    winners["Prompt ID"] = winners.strategy.map(codes)
    winners["Strategy"] = winners.strategy.map(names)
    bar = go.Figure(go.Bar(
        x=winners.Margin, y=winners["Prompt ID"], orientation="h", width=.52,
        marker_color=TEAL, text=[f"{v:.3f}" for v in winners.Margin],
        textposition="outside", textfont=dict(size=11), cliponaxis=False,
        customdata=winners[["Strategy", "predicted_class"]].to_numpy(),
        hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>Margin: %{x:.4f}<extra></extra>"))
    bar = style(bar, "Top-1 / Top-2 margin", "Cosine score difference", "")
    bar.update_layout(margin=dict(l=52, r=55, t=68, b=70))
    bar.update_xaxes(range=[0, max(.01, float(winners.Margin.max()))*1.35],
                     tickangle=0, nticks=5, tickformat=".3f", title_standoff=14)
    bar.update_yaxes(categoryorder="array", categoryarray=ids, autorange="reversed",
                     tickangle=0, showgrid=False, tickfont=dict(size=11))
    return matrix, bar, winners


def audio_pca(projection: pd.DataFrame, variance: list[float]) -> go.Figure:
    """Display measured audio PCA coordinates with sound-family colors and
    variance.

    Parameters
    ----------
    projection : DataFrame
        Recorded PC1 and PC2 coordinates with class and family metadata.
    variance : sequence
        Explained variance fractions in component order.

    Returns
    -------
    Figure
        PC1 and PC2 scores colored by sound family with explained variance
        on the axes.
    """
    from esc.evaluation.diagnostics import GROUPS

    colors = ["#005FCC", "#167C80", "#A45BB3", "#C2410C", "#64748B"]
    short = ["Animals", "Nature", "Human", "Domestic", "Urban"]
    fig = go.Figure()
    for family, label, color in zip(GROUPS, short, colors):
        group = projection.loc[projection.family.eq(family)]
        fig.add_trace(go.Scattergl(
            x=group.pc1, y=group.pc2, mode="markers", name=label,
            marker=dict(size=5, color=color, opacity=.65),
            customdata=group[["true_class", "filename", "family", "fold"]].to_numpy(),
            hovertemplate="%{customdata[2]}<br>%{customdata[0]}<br>"
                          "%{customdata[1]} · Fold %{customdata[3]}<br>"
                          "PC1: %{x:.3f} · PC2: %{y:.3f}<extra></extra>",
        ))
    fig = style(fig, "PCA of audio embeddings",
                f"PC1 ({variance[0]:.1%})", f"PC2 ({variance[1]:.1%})")
    fig.update_layout(
        margin=dict(l=64, r=20, t=68, b=110),
        legend=dict(orientation="h", x=.5, xanchor="center", y=-.25,
                    yanchor="top", font=dict(size=10), entrywidth=72,
                    entrywidthmode="pixels"),
        hovermode="closest",
    )
    fig.update_xaxes(tickangle=0, nticks=5, tickformat=".2f", title_standoff=12,
                     zeroline=True, zerolinecolor="#CFD8E3")
    fig.update_yaxes(tickangle=0, nticks=5, tickformat=".2f", title_standoff=12,
                     zeroline=True, zerolinecolor="#CFD8E3")
    return fig


def clip_prompt_gains(results) -> go.Figure:
    """Rank the selected recording's ten prompts by Top-1 cosine gain.

    Parameters
    ----------
    results : DataFrame
        One clip's Top-1 similarities by strategy, including class_only.

    Returns
    -------
    Figure
        Per-clip cosine differences relative to class_only, independent of
        aggregate accuracy.
    """
    baseline = float(results.loc[results.strategy.eq("class_only"), "top1_similarity"].iloc[0])
    d = results.sort_values(["top1_similarity", "strategy"]).copy()
    delta = d.top1_similarity - baseline
    labels = d.strategy.map(STRATEGY_DISPLAY_NAMES)
    custom = list(zip(d.predicted_class.map(fmt_label), d.top1_similarity,
                      d.correct.map({True: "Correct", False: "Incorrect"})))
    fig = go.Figure(go.Bar(
        x=delta, y=labels, orientation="h",
        marker_color=[TEAL if v > 0 else ORANGE if v < 0 else GRAY for v in delta],
        text=[f"{v:+.3f}" for v in delta], textposition="outside", cliponaxis=False,
        customdata=custom,
        hovertemplate="%{y}<br>Gain: %{x:+.4f}<br>Top-1 similarity: %{customdata[1]:.4f}"
                      "<br>Prediction: %{customdata[0]} (%{customdata[2]})<extra></extra>",
    ))
    span = max(float(delta.max() - delta.min()), .02)
    fig.update_xaxes(range=[min(0, float(delta.min())) - span*.22,
                            max(0, float(delta.max())) + span*.30])
    return style(fig, "Prompt gain — selected audio", "Top-1 cosine similarity gain")
