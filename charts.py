"""Chart functions for Part C. Each returns a matplotlib Figure; nothing is saved."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRO = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _closed(tickets):
    return tickets[tickets["resolution_hours"].notna()]


def chart_city_bar(tickets):
    c = _closed(tickets)
    m = c[c["city"].isin(METRO)].groupby("city")["resolution_hours"].mean().reindex(METRO)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(m.index, m.values)
    ax.set_ylim(0, float(m.max()) * 1.15)                          # bars start at 0
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_title("%s is slowest at %.1f hours; %s fastest at %.1f hours"
                 % (m.idxmax(), m.max(), m.idxmin(), m.min()))
    return fig


def chart_resolution_hist(tickets):
    x = _closed(tickets)["resolution_hours"].astype(float)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(x, bins=30)
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Tickets")
    ax.set_title("Median %.1f h but mean %.1f h: a long right tail" % (x.median(), x.mean()))
    return fig


def chart_corr_heatmap(features):
    corr = features.select_dtypes(include=[np.number]).corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)))
    ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax)
    if "churned" in corr:
        s = corr["churned"].drop("churned")
        top = s.abs().idxmax()
        ax.set_title("%s has the strongest link to churn (r = %.2f)" % (top, s[top]))
    else:
        ax.set_title("Correlation of %d numeric columns" % len(corr))
    return fig
