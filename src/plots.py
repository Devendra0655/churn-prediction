from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_feature_importance(importances: pd.Series, top: int, path: Path) -> Path:
    """Save a horizontal bar chart of the top feature importances."""
    best = importances.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(best.index, best.to_numpy(), color="#0072B2")
    ax.bar_label(bars, labels=[f"{value:.3f}" for value in best], padding=3, fontsize=8)
    ax.set(title=f"Top {top} feature importances (Random Forest)", xlabel="Importance (mean decrease in impurity)", ylabel="Feature")
    ax.margins(x=0.1)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, alpha=0.4)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
