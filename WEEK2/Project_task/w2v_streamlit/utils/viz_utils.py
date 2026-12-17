"""PCA / t-SNE embedding visualisation helpers."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def _reduce(vectors: np.ndarray, method: str) -> np.ndarray:
    if method == "PCA":
        return PCA(n_components=2, random_state=42).fit_transform(vectors)
    if method == "t-SNE":
        # perplexity must be < n_samples
        n = vectors.shape[0]
        perplexity = max(2, min(30, n - 1))
        return TSNE(
            n_components=2, perplexity=perplexity, random_state=42, init="pca"
        ).fit_transform(vectors)
    raise ValueError(f"Unknown method {method}")


def embedding_scatter(
    words: list[str],
    vectors: np.ndarray,
    method: str = "PCA",
    color: list[str] | None = None,
) -> "plotly.graph_objects.Figure":
    """Return a Plotly scatter plot for word embeddings."""
    coords = _reduce(vectors, method)
    df = pd.DataFrame(
        {
            "x": coords[:, 0],
            "y": coords[:, 1],
            "word": words,
            "group": color if color is not None else "all",
        }
    )
    fig = px.scatter(
        df,
        x="x",
        y="y",
        text="word",
        color="group",
        width=750,
        height=550,
        title=f"Word Embeddings ({method})",
    )
    fig.update_traces(textposition="top center", marker=dict(size=10))
    fig.update_layout(showlegend=False)
    return fig