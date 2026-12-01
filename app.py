import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from scipy.cluster.hierarchy import dendrogram
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.utils.multiclass import type_of_target

from classifiers import (
    bin_label_names,
    order_class_labels,
    C45Classifier,
    KNNClassifier,
    NotApplicableError,
    best_k,
    fit_cart_ccp,
    fit_mlp,
    mlp_param_study,
)
from dataio import read_dataset
from clustering import denclue_clustering, diana_clustering, find_elbow_k
from regression import fit_linear_regression

warnings.filterwarnings("ignore")

try:
    from sklearn_extra.cluster import KMedoids
except ImportError:
    KMedoids = None

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataMine Studio",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global Chart Style ────────────────────────────────────────────────────────
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#374151",
        "axes.titlecolor": "#1E293B",
        "xtick.color": "#64748B",
        "ytick.color": "#64748B",
        "grid.color": "#E2E8F0",
        "grid.alpha": 0.6,
        "text.color": "#374151",
        "font.family": "sans-serif",
    }
)
# Categorical palette: brand red first, then hues far apart so adjacent clusters /
# models stay distinguishable (two reds side by side looked like one cluster).
PALETTE = [
    "#9B1C1C",
    "#0284C7",
    "#D97706",
    "#059669",
    "#7C3AED",
    "#DB2777",
    "#0891B2",
    "#65A30D",
    "#F97316",
    "#DC2626",
]

# ── CSS ───────────────────────────────────────────────────────────────────────
# Neutral surfaces; the brand red is reserved for the accent (primary actions,
# active tab, section numbers) so it never competes with error messages.
st.markdown(
    """
<style>
:root {
    --dm-accent: #9B1C1C;
    --dm-accent-soft: #FEF2F2;
    --dm-border: #E7E5E4;
    --dm-text: #1C1917;
    --dm-muted: #78716C;
}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }

/* ── Sidebar ── */
[data-testid="stSidebar"] { border-right: 1px solid var(--dm-border); }
[data-testid="stSidebar"] h3 {
    font-size: 12px; font-weight: 700; text-transform: uppercase;
    letter-spacing: .6px; color: var(--dm-muted);
}
.dm-algos { font-size: 13px; line-height: 1.55; color: var(--dm-text); margin: 0 0 10px 0; }
.dm-algos b { display: block; font-size: 12px; color: var(--dm-accent); margin-top: 8px; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--dm-border); }
.stTabs [data-baseweb="tab"] { padding: 10px 18px; }
.stTabs [data-baseweb="tab"] p { font-size: 15px; font-weight: 600; }
.stTabs .stTabs [data-baseweb="tab"] { padding: 6px 14px; }
.stTabs .stTabs [data-baseweb="tab"] p { font-size: 14px; font-weight: 500; }

/* ── Section heading ── */
.sec-header {
    display: flex; align-items: baseline; gap: 10px;
    margin: 18px 0 12px 0; padding-bottom: 6px;
    border-bottom: 1px solid var(--dm-border);
}
.sec-badge {
    color: var(--dm-accent); font-size: 12px; font-weight: 700;
    letter-spacing: .6px; text-transform: uppercase;
    font-variant-numeric: tabular-nums;
}
.sec-title { font-size: 1.1rem; font-weight: 700; color: var(--dm-text); margin: 0; }

/* ── Buttons ── */
.stButton > button { border-radius: 8px; font-weight: 600; }

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: white; border: 1px solid var(--dm-border);
    border-radius: 10px; padding: 12px 14px;
}
[data-testid="stMetricLabel"] p { color: var(--dm-muted); font-weight: 600; font-size: 12px; }
[data-testid="stMetricValue"] { font-weight: 700; color: var(--dm-text); font-size: 1.5rem; }

/* ── Misc ── */
.stAlert { border-radius: 8px; }
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
</style>
""",
    unsafe_allow_html=True,
)


# ── Helpers ──────────────────────────────────────────────────────────────────
def section(badge: str, title: str):
    st.markdown(
        f'<div class="sec-header">'
        f'<span class="sec-badge">{badge}</span>'
        f'<span class="sec-title">{title}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


# A numeric target with more distinct values than this is treated as continuous.
MAX_CLASSES = 20


def make_chart_fig(nrows=1, ncols=1, **kw):
    fig, ax = plt.subplots(nrows, ncols, **kw)
    fig.patch.set_facecolor("white")
    return fig, ax


def silhouette_or_none(X: np.ndarray, labels: np.ndarray) -> float | None:
    """Silhouette of the non-noise points, or None where it is undefined.

    It needs 2 <= clusters <= points - 1: one cluster, or every point in its
    own cluster (DENCLUE with a tiny sigma), has no silhouette.
    """
    valid = labels != -1
    n_clusters = len(np.unique(labels[valid]))
    if 2 <= n_clusters <= valid.sum() - 1:
        return silhouette_score(X[valid], labels[valid])
    return None


CLUSTER_BARS_MAX = 30  # composition chart: show the largest clusters only


def plot_clusters(components: np.ndarray, labels: np.ndarray, title: str):
    fig, ax = make_chart_fig(figsize=(7, 4.5))
    unique = np.unique(labels)
    if len(unique) > len(PALETTE):  # one scatter call per cluster is too slow
        colours = np.array(PALETTE)[np.searchsorted(unique, labels) % len(PALETTE)]
        colours[labels == -1] = "#94A3B8"  # noise
        ax.scatter(components[:, 0], components[:, 1], c=colours, s=20, alpha=0.85)
        unique = []
    for i, uid in enumerate(unique):
        mask = labels == uid
        lbl = "Noise" if uid == -1 else f"Cluster {uid}"
        clr = "#94A3B8" if uid == -1 else PALETTE[i % len(PALETTE)]
        ax.scatter(
            components[mask, 0],
            components[mask, 1],
            c=clr,
            label=lbl,
            s=45,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.5,
        )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("PC 1", fontsize=10)
    ax.set_ylabel("PC 2", fontsize=10)
    if 0 < len(unique) <= 12:
        ax.legend(loc="best", fontsize=9, framealpha=0.8)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


# ── Session State ─────────────────────────────────────────────────────────────
for key in (
    "df",
    "processed_df",
    # file tracking: prevents re-read on every rerun
    "_last_file_id",
    # preprocessing exploration / viz persistence
    "prep_viz",
    # clustering
    "elbow_distortions",
    "elbow_max_k",
    "dendro_Z",
    "dendro_title",
    "elbow_suggested_k",
    "elbow_X_hash",
    "clust_labels",
    "clust_comp2d",
    "clust_algo",
    "compare_results",
    "compare_comp2d",
    "compare_X_hash",
    # supervised
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "X_raw",
    "comparison_df",
    "comparison_skipped",
    "single_model_results",
    "mlp_study",
    "reg_results",
):
    if key not in st.session_state:
        st.session_state[key] = None

# Results computed FROM the data. They become invalid whenever the data changes.
DERIVED_KEYS = (
    "elbow_distortions",
    "elbow_max_k",
    "elbow_suggested_k",
    "elbow_X_hash",
    "dendro_Z",
    "dendro_title",
    "clust_labels",
    "clust_comp2d",
    "clust_algo",
    "compare_results",
    "compare_comp2d",
    "compare_X_hash",
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "X_raw",
    "comparison_df",
    "comparison_skipped",
    "single_model_results",
    "mlp_study",
    "reg_results",
)


def set_processed_df(new_df: pd.DataFrame):
    """Replace the working dataset and discard every result computed on the old one."""
    st.session_state.processed_df = new_df
    for k in DERIVED_KEYS:
        st.session_state[k] = None


# ── App Title ─────────────────────────────────────────────────────────────────
st.markdown(
    '<h1 style="font-size:1.9rem;font-weight:800;color:#1C1917;margin-bottom:0">'
    '<span style="color:#9B1C1C">⬡</span> DataMine Studio</h1>'
    '<p style="color:#78716C;margin:2px 0 12px 0">'
    "Preprocessing, clustering, classification and regression on any CSV or ARFF file</p>",
    unsafe_allow_html=True,
)

# ── Classifiers ───────────────────────────────────────────────────────────────
CLASSIFIERS = [
    "Logistic Regression",
    "Decision Tree (unpruned)",
    "Random Forest",
    "k-NN",
    "Gaussian NB",
    "Multinomial NB",
    "C4.5",
    "CART",
    "MLP",
]
KNN_MAX_K = 10
SAMPLE_SUGGESTED = 10_000  # rows: every algorithm runs in minutes at this size


def classification_metrics(y_true, y_pred) -> dict:
    avg = "weighted"
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average=avg, zero_division=0),
    }


def train_classifier(name: str, X_tr, y_tr, X_te, y_te, X_raw=None):
    """Fit `name` on the training set and predict the test set.

    Returns (y_pred, fitted_model, extras); extras holds algorithm-specific
    results shown in the detailed view (e.g. the k-NN sweep). `X_raw` holds the
    features before one-hot encoding (same index), used by C4.5.
    """
    extras = {}
    if name == "k-NN":
        # TP1: try k = 1..10, keep the k with the highest precision.
        max_k = min(KNN_MAX_K, len(X_tr))
        model = KNNClassifier(k=max_k).fit(X_tr, y_tr)
        nbrs = model.neighbours(X_te)
        sweep = []
        for k in range(1, max_k + 1):
            model.k = k
            sweep.append(
                {
                    "k": k,
                    **classification_metrics(y_te, model.predict_from_neighbours(nbrs)),
                }
            )
        model.k = best_k(sweep)
        extras = {"knn_sweep": sweep, "best_k": model.k}
        return model.predict_from_neighbours(nbrs), model, extras

    if name in ("Gaussian NB", "Multinomial NB"):
        # TP2/3: both variants trained on the same split, shown side by side.
        X_tr_d, X_te_d = np.asarray(X_tr, dtype=float), np.asarray(X_te, dtype=float)
        multinomial_ok = (X_tr_d >= 0).all() and (X_te_d >= 0).all()
        if name == "Multinomial NB" and not multinomial_ok:
            raise NotApplicableError(
                "Multinomial NB models counts/frequencies and needs non-negative features. "
                "Some features are negative (e.g. after Standardization): use Min-Max Scaling "
                "in Preprocessing, or choose Gaussian NB."
            )
        fitted = {"Gaussian NB": GaussianNB().fit(X_tr_d, y_tr)}
        if multinomial_ok:
            fitted["Multinomial NB"] = MultinomialNB().fit(X_tr_d, y_tr)
        extras = {
            "nb_comparison": {
                nb_name: classification_metrics(y_te, nb.predict(X_te_d))
                for nb_name, nb in fitted.items()
            }
        }
        model = fitted[name]
        return model.predict(X_te_d), model, extras

    if name == "C4.5":
        # TP3: original (non one-hot) columns, pruned vs unpruned tree.
        raw_tr = X_raw.loc[X_tr.index] if X_raw is not None else X_tr
        raw_te = X_raw.loc[X_te.index] if X_raw is not None else X_te
        trees = {
            "C4.5 unpruned": C45Classifier(prune=False).fit(raw_tr, y_tr),
            "C4.5 pruned": C45Classifier(prune=True).fit(raw_tr, y_tr),
        }
        stats = {
            label: {
                "Leaves": tree.n_leaves,
                "Depth": tree.depth,
                "Train accuracy": accuracy_score(y_tr, tree.predict(raw_tr)),
                "Test accuracy": accuracy_score(y_te, tree.predict(raw_te)),
            }
            for label, tree in trees.items()
        }
        model = trees["C4.5 pruned"]
        return model.predict(raw_te), model, {"c45_stats": stats, "c45_tree": model}

    if name == "CART":
        # TP3: Gini tree, ccp_alpha chosen by stratified CV on the training set.
        cart = fit_cart_ccp(X_tr, y_tr, random_state=42)
        stats = {
            label: {
                "Leaves": tree.get_n_leaves(),
                "Depth": tree.get_depth(),
                "Train accuracy": tree.score(X_tr, y_tr),
                "Test accuracy": tree.score(X_te, y_te),
            }
            for label, tree in (
                ("CART unpruned", cart["unpruned"]),
                ("CART pruned", cart["pruned"]),
            )
        }
        path = {k: cart[k] for k in ("alphas", "scores", "alpha", "n_folds")}
        model = cart["pruned"]
        return (
            model.predict(X_te),
            model,
            {"cart_stats": stats, "cart_path": path, "cart_tree": model},
        )

    if name == "MLP":
        # TP5: scaler + MLPClassifier(16, 8) in one pipeline fitted on the training set.
        info = fit_mlp(X_tr, y_tr, random_state=42)
        model = info.pop("model")
        proba = model.predict_proba(X_te.iloc[:8])
        preview = pd.DataFrame(
            {
                "Actual": y_te.iloc[:8].astype(str).values,
                "Predicted": model.predict(X_te.iloc[:8]).astype(str),
            }
        )
        for i, cls in enumerate(model.classes_):
            preview[f"P({cls})"] = proba[:, i].round(4)
        return model.predict(X_te), model, {"mlp_info": info, "mlp_proba": preview}

    lr_solver = "liblinear" if y_tr.nunique() <= 2 else "lbfgs"
    model = {
        "Logistic Regression": lambda: LogisticRegression(
            solver=lr_solver, max_iter=500
        ),
        "Decision Tree (unpruned)": lambda: DecisionTreeClassifier(random_state=42),
        "Random Forest": lambda: RandomForestClassifier(random_state=42),
    }[name]()
    model.fit(X_tr, y_tr)
    return model.predict(X_te), model, extras


C45_MAX_DRAWN_LEAVES = 30


def draw_c45_tree(tree: C45Classifier):
    """TP3 drawing: internal nodes show the attribute, leaves the class, with class counts."""
    n_leaves, height = tree.n_leaves, max(tree.depth, 1)
    fig, ax = make_chart_fig(figsize=(max(8, n_leaves * 1.3), max(4, height * 1.6)))
    rank = iter(range(n_leaves))
    colours = {c: PALETTE[i % len(PALETTE)] for i, c in enumerate(tree.classes_)}

    def place(node, level):
        y = 1 - level / height
        if node.is_leaf:
            x = (next(rank) + 0.5) / n_leaves
        else:
            kids = [
                (key, place(child, level + 1)) for key, child in node.children.items()
            ]
            x = float(np.mean([pos[0] for _, pos in kids]))
            for key, (xc, yc) in kids:
                ax.plot([x, xc], [y, yc], color="#94A3B8", lw=1, zorder=1)
                edge = (
                    f"{key} {node.threshold:.3g}"
                    if node.threshold is not None
                    else str(key)
                )
                ax.text(
                    (x + xc) / 2,
                    (y + yc) / 2,
                    edge,
                    fontsize=8,
                    ha="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"),
                )
        counts = "/".join(str(int(v)) for v in node.counts)
        text = (
            f"{node.label}\n[{counts}]"
            if node.is_leaf
            else f"{node.attribute}\n[{counts}]"
        )
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=9,
            zorder=2,
            color="white" if node.is_leaf else "#1E293B",
            bbox=dict(
                boxstyle="round",
                fc=colours[node.label] if node.is_leaf else "#F1F5F9",
                ec="#475569",
            ),
        )
        return x, y

    place(tree.root_, 0)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.12, 1.12)
    ax.axis("off")
    ax.set_title(
        f"C4.5 pruned tree  [{' / '.join(map(str, tree.classes_))}]", fontweight="bold"
    )
    fig.tight_layout()
    return fig


def render_c45(stats: dict[str, dict], tree: C45Classifier):
    """TP3 §2: pruned vs unpruned C4.5 and the pruned tree."""
    st.divider()
    section("C4.5", "Gain Ratio Tree with Pessimistic Pruning")
    st.caption(
        "Gain ratio (among splits with at least average gain), binary thresholds on numeric "
        "attributes, one branch per category, pessimistic pruning with confidence factor 0.25."
    )
    st.dataframe(
        pd.DataFrame(stats).T.style.format(
            {
                "Leaves": "{:.0f}",
                "Depth": "{:.0f}",
                "Train accuracy": "{:.3f}",
                "Test accuracy": "{:.3f}",
            }
        ),
        width="stretch",
    )
    if tree.n_leaves <= C45_MAX_DRAWN_LEAVES:
        st.pyplot(draw_c45_tree(tree))
    else:
        st.info(
            f"The pruned tree has {tree.n_leaves} leaves: too many to draw legibly, "
            "see the text view below."
        )
    with st.expander(
        "Tree as text rules", expanded=tree.n_leaves > C45_MAX_DRAWN_LEAVES
    ):
        st.code(tree.to_text(), language=None)


def render_mlp(info: dict, proba: pd.DataFrame):
    """TP5: convergence, loss curve, probabilities, and the hyperparameter study."""
    st.divider()
    section("MLP", "Neural Network (Multilayer Perceptron)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Layers", " → ".join(map(str, info["layers"])))
    c2.metric("Iterations", f"{info['n_iter']} / {info['max_iter']}")
    c3.metric("Final loss", f"{info['loss']:.4f}")
    c4.metric("Converged", "Yes" if info["converged"] else "No")
    if not info["converged"]:
        st.warning("The network hit the iteration limit before converging.")
    st.caption(
        f"ReLU hidden layers, output activation: {info['out_activation']}. "
        "Features standardised with training-set statistics only (pipeline)."
    )
    fig, ax = make_chart_fig(figsize=(8, 3.4))
    ax.plot(info["loss_curve"], color=PALETTE[0], linewidth=2)
    ax.set_xlabel("Iteration (epoch)")
    ax.set_ylabel("Loss (cross-entropy)")
    ax.set_title("MLP learning curve", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown("**Predicted probabilities** (first test rows)")
    st.dataframe(proba, hide_index=True, width="stretch")

    st.markdown("**Influence of the network's parameters**")
    st.caption(
        "One parameter varied at a time; stratified 7-fold CV on the training set, then the "
        "test set. 18 configurations: this can take about a minute."
    )
    if st.button("Run hyperparameter study", type="primary"):
        bar = st.progress(0.0, text="Starting…")
        st.session_state.mlp_study = pd.DataFrame(
            mlp_param_study(
                st.session_state.X_train,
                st.session_state.y_train,
                st.session_state.X_test,
                st.session_state.y_test,
                random_state=42,
                on_progress=lambda done, total, label: bar.progress(
                    done / total, text=f"{done}/{total} · {label}"
                ),
            )
        )
        bar.empty()
    study = st.session_state.mlp_study
    if study is not None:
        st.dataframe(
            study.style.format(
                {"CV mean": "{:.4f}", "CV std": "{:.4f}", "Test accuracy": "{:.4f}"}
            ),
            hide_index=True,
            width="stretch",
        )
        fig, axes = make_chart_fig(1, 4, figsize=(16, 3.8), sharey=True)
        for ax, (family, group) in zip(axes, study.groupby("Parameter", sort=False)):
            ax.errorbar(
                group["Value"],
                group["CV mean"],
                yerr=group["CV std"],
                marker="o",
                capsize=4,
                color=PALETTE[0],
                label="CV",
            )
            ax.plot(
                group["Value"],
                group["Test accuracy"],
                marker="s",
                linestyle="--",
                color=PALETTE[1],
                label="Test",
            )
            ax.set_title(family, fontweight="bold")
            ax.tick_params(axis="x", rotation=35)
            ax.grid(True, linestyle="--", alpha=0.4)
        axes[0].set_ylabel("Accuracy")
        axes[0].legend()
        fig.tight_layout()
        st.pyplot(fig)


def render_cart(
    stats: dict[str, dict],
    path: dict,
    tree: DecisionTreeClassifier,
    feat_names: list[str],
):
    """TP3 §3: CART with cost-complexity pruning, ccp_alpha chosen by CV."""
    st.divider()
    section("CART", "Gini Tree with Cost-Complexity Pruning")
    c1, c2 = st.columns([1, 3])
    c1.metric("ccp_alpha", f"{path['alpha']:.4f}")
    c2.caption(
        f"Candidate alphas from the cost-complexity pruning path, each scored by stratified "
        f"{path['n_folds']}-fold cross-validation on the training set only. Best mean accuracy wins; "
        "on ties the largest alpha (simplest tree)."
    )
    st.dataframe(
        pd.DataFrame(stats).T.style.format(
            {
                "Leaves": "{:.0f}",
                "Depth": "{:.0f}",
                "Train accuracy": "{:.3f}",
                "Test accuracy": "{:.3f}",
            }
        ),
        width="stretch",
    )
    fig, ax = make_chart_fig(figsize=(8, 3.5))
    ax.plot(
        path["alphas"],
        path["scores"],
        marker="o",
        drawstyle="steps-post",
        color=PALETTE[1],
    )
    ax.axvline(
        path["alpha"],
        color=PALETTE[0],
        linestyle="--",
        label=f"chosen alpha = {path['alpha']:.4f}",
    )
    ax.set_xlabel("ccp_alpha")
    ax.set_ylabel("Mean CV accuracy")
    ax.set_title("CART: CV accuracy per ccp_alpha", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)
    if tree.get_n_leaves() <= C45_MAX_DRAWN_LEAVES:
        fig_t, ax_t = make_chart_fig(
            figsize=(max(10, tree.get_n_leaves() * 1.4), max(5, tree.get_depth() * 1.8))
        )
        plot_tree(
            tree,
            feature_names=feat_names,
            class_names=[str(c) for c in tree.classes_],
            filled=True,
            rounded=True,
            fontsize=9,
            ax=ax_t,
        )
        ax_t.set_title("CART pruned tree", fontweight="bold")
        fig_t.tight_layout()
        st.pyplot(fig_t)
    else:
        st.info(
            f"The pruned tree has {tree.get_n_leaves()} leaves: too many to draw legibly, "
            "see the text view below."
        )
    with st.expander(
        "Tree as text rules", expanded=bool(tree.get_n_leaves() > C45_MAX_DRAWN_LEAVES)
    ):
        st.code(export_text(tree, feature_names=feat_names), language=None)


def render_nb_comparison(scores: dict[str, dict]):
    """TP2/3 §6: GaussianNB vs MultinomialNB on the same split."""
    st.divider()
    section("NB", "Gaussian vs Multinomial Naive Bayes")
    if "Multinomial NB" not in scores:
        st.info("Multinomial NB not shown: it needs non-negative features.")
    nb_df = pd.DataFrame(scores).T
    st.dataframe(nb_df.style.format("{:.4f}"), width="stretch")
    fig, ax = make_chart_fig(figsize=(8, 3.6))
    x = np.arange(len(nb_df.columns))
    w = 0.8 / len(nb_df)
    for i, (name, row) in enumerate(nb_df.iterrows()):
        bars = ax.bar(
            x + i * w,
            row.values,
            w - 0.02,
            label=name,
            color=PALETTE[i],
            edgecolor="white",
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x + w * (len(nb_df) - 1) / 2)
    ax.set_xticklabels(nb_df.columns)
    ax.set_ylim(0, 1.15)
    ax.set_title("GaussianNB vs MultinomialNB", fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)


def render_knn_sweep(sweep: list[dict], k_best: int):
    """TP1 §8-9: metrics for every k and the chosen k (highest precision)."""
    st.divider()
    section("k-NN", "Choice of k")
    c1, c2 = st.columns([1, 3])
    c1.metric("Best k", k_best)
    c2.caption(
        "k = 1…10 tried on the test set (as in TP1); best k = highest precision, "
        "smallest k on ties. Features are z-scored with training-set statistics only."
    )
    sweep_df = pd.DataFrame(sweep)
    fig, ax = make_chart_fig(figsize=(8, 3.8))
    for i, metric in enumerate(["Accuracy", "Precision", "Recall", "F1-Score"]):
        ax.plot(
            sweep_df["k"],
            sweep_df[metric],
            "o-",
            color=PALETTE[i],
            label=metric,
            linewidth=2,
        )
    ax.axvline(k_best, color="#94A3B8", linestyle="--", linewidth=1.5)
    ax.set_xticks(sweep_df["k"])
    ax.set_xlabel("k")
    ax.set_ylabel("Score")
    ax.set_title("k-NN: metrics per k", fontweight="bold")
    ax.legend(fontsize=9, framealpha=0.85)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)
    st.dataframe(
        sweep_df.style.format(
            {m: "{:.4f}" for m in ["Accuracy", "Precision", "Recall", "F1-Score"]}
        ).highlight_max(subset=["Precision"], color="#FEE2E2"),
        hide_index=True,
        width="stretch",
    )


tab1, tab2, tab3 = st.tabs(
    [
        ":material/tune: Preprocessing",
        ":material/bubble_chart: Clustering",
        ":material/model_training: Supervised Learning",
    ]
)

# ═══════════════════════════════════════════════════════════════════
# VOLET 1: PREPROCESSING
# ═══════════════════════════════════════════════════════════════════
# A numeric column with at most this many distinct whole-number values is most
# likely a class label (Iris "target", Pima "Outcome"), so it is not scaled by default.
LABEL_MAX_VALUES = 10


def looks_like_class_label(col: pd.Series) -> bool:
    values = col.dropna()
    return values.nunique() <= LABEL_MAX_VALUES and bool(np.all(np.mod(values, 1) == 0))


def elapsed(since: float) -> str:
    """Seconds since `since` (a time.perf_counter() value), e.g. '2.4 s'."""
    return f"{time.perf_counter() - since:.1f} s"


def notify_after_rerun(message: str):
    """Queue a toast for the next run (anything shown before st.rerun() is lost)."""
    st.session_state["_toast"] = message


def render_preprocessing():
    if st.session_state.get("_toast"):
        st.toast(st.session_state.pop("_toast"), icon=":material/check_circle:")

    # ── Import ──
    section("FILE", "Data Import")
    uploaded_file = st.file_uploader(
        "Upload a CSV or ARFF file",
        type=["csv", "arff"],
        label_visibility="collapsed",
    )
    if uploaded_file is not None:
        # Streamlit returns the file object on every rerun while it's loaded.
        # We only re-read when the file actually changes (different name or size).
        _file_id = (uploaded_file.name, uploaded_file.size)
        if _file_id != st.session_state._last_file_id:
            try:
                new_df = read_dataset(uploaded_file.getvalue(), uploaded_file.name)
            except ValueError as e:
                # Not stored as the last file, so the error stays visible on
                # reruns; any dataset loaded before stays in use.
                st.error(f"Could not load **{uploaded_file.name}**: {e}")
            else:
                st.session_state._last_file_id = _file_id
                st.session_state.df = new_df
                set_processed_df(new_df.copy())
                st.session_state.prep_viz = None
                st.session_state.pop("_before_sample", None)
                for _k in ("prep_show_stats", "prep_show_dtypes"):  # widget keys
                    st.session_state.pop(_k, None)

    if st.session_state.df is None:
        st.info("Upload a CSV or ARFF file to get started.")
        return

    df = st.session_state.processed_df
    # Shown on every run (not only the upload run) so the layout below stays put
    # and the sub-tabs keep their selection across reruns.
    st.caption(
        f"Working on **{st.session_state._last_file_id[0]}**: "
        f"{len(df):,} rows × {len(df.columns)} columns"
    )

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    t_explore, t_clean, t_norm, t_viz = st.tabs(
        [
            ":material/search: Explore",
            ":material/cleaning_services: Clean",
            ":material/straighten: Normalise",
            ":material/insert_chart: Visualise",
        ]
    )

    # ── Exploration ──
    with t_explore:
        st.dataframe(df.head(8), width="stretch")
        col_e1, col_e2 = st.columns(2)
        with col_e1:
            if st.toggle("Descriptive statistics", key="prep_show_stats"):
                st.dataframe(df.describe(include="all"), width="stretch")
        with col_e2:
            if st.toggle("Data types & nulls", key="prep_show_dtypes"):
                st.dataframe(
                    pd.DataFrame(
                        {
                            "dtype": df.dtypes.astype(
                                str
                            ),  # str avoids PyArrow serialization failure
                            "nulls": df.isnull().sum(),
                            "null_%": (df.isnull().mean() * 100).round(2),
                        }
                    ),
                    width="stretch",
                )

    # ── Cleaning ──
    with t_clean:
        missing_total = int(df.isnull().sum().sum())
        if missing_total:
            st.warning(
                f"**{missing_total}** missing values detected across the dataset."
            )
        else:
            st.success("No missing values detected: nothing to clean.")
        nothing_to_clean = missing_total == 0

        col_c1, col_c2 = st.columns([1, 2])
        with col_c1:
            if st.button(
                "Drop rows with NaN", type="primary", disabled=nothing_to_clean
            ):
                set_processed_df(df.dropna())
                notify_after_rerun(
                    f"Dropped {len(df) - len(df.dropna())} rows with missing values."
                )
                st.rerun()
        with col_c2:
            fill_strategy = st.selectbox(
                "Fill strategy", ["Mean", "Median", "Mode"], disabled=nothing_to_clean
            )
            if st.button(
                "Fill Missing Values", type="primary", disabled=nothing_to_clean
            ):
                df_filled = df.copy()
                for col in df_filled.columns:
                    if is_numeric_dtype(df_filled[col]) and not is_bool_dtype(
                        df_filled[col]
                    ):
                        if fill_strategy == "Mean":
                            df_filled[col] = df_filled[col].fillna(
                                df_filled[col].mean()
                            )
                        elif fill_strategy == "Median":
                            df_filled[col] = df_filled[col].fillna(
                                df_filled[col].median()
                            )
                        else:
                            mv = df_filled[col].mode(dropna=True)
                            if not mv.empty:
                                df_filled[col] = df_filled[col].fillna(mv[0])
                    else:
                        mv = df_filled[col].mode(dropna=True)
                        if not mv.empty:
                            df_filled[col] = df_filled[col].fillna(mv[0])
                set_processed_df(df_filled)
                notify_after_rerun(f"Missing values filled using {fill_strategy}.")
                st.rerun()

        st.divider()
        st.markdown("**Random sample of rows**")
        st.caption(
            "Large datasets make k-NN, CART, the MLP study and most clustering "
            "algorithms slow or out of memory. Keep a random subset of rows instead "
            f"(fixed seed, so the same rows each time). Suggested: {SAMPLE_SUGGESTED:,}."
        )
        col_s1, col_s2 = st.columns([1, 2])
        with col_s1:
            n_keep = st.number_input(
                "Rows to keep",
                min_value=1,
                max_value=len(df),
                value=min(SAMPLE_SUGGESTED, len(df)),
                step=1000,
            )
        with col_s2:
            st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
            if st.button(
                "Keep random rows", type="primary", disabled=n_keep >= len(df)
            ):
                st.session_state.setdefault("_before_sample", df)
                set_processed_df(df.sample(n=int(n_keep), random_state=42))
                notify_after_rerun(f"Kept {int(n_keep):,} random rows of {len(df):,}.")
                st.rerun()
        _full = st.session_state.get("_before_sample")
        if _full is not None:
            if st.button("Restore all rows"):
                del st.session_state["_before_sample"]
                set_processed_df(_full)
                notify_after_rerun(f"Restored all {len(_full):,} rows.")
                st.rerun()
            st.caption(
                "Restoring brings back the data as it was before sampling: "
                "cleaning or normalisation done after sampling is undone."
            )

    # ── Normalisation ──
    with t_norm:
        if not num_cols:
            st.info("No numeric columns found.")
        else:
            label_like = [c for c in num_cols if looks_like_class_label(df[c])]
            col_n1, col_n2 = st.columns([2, 1])
            with col_n1:
                selected_cols = st.multiselect(
                    "Columns to normalise",
                    num_cols,
                    default=[c for c in num_cols if c not in label_like],
                )
            with col_n2:
                norm_strategy = st.selectbox(
                    "Method", ["Min-Max Scaling", "Standardization"]
                )
            if label_like:
                st.caption(
                    "Left out by default because they look like class labels "
                    f"(at most {LABEL_MAX_VALUES} whole-number values): "
                    + ", ".join(f"`{c}`" for c in label_like)
                )
            if st.button("Apply Normalisation", type="primary"):
                if not selected_cols:
                    st.warning("Select at least one column.")
                else:
                    scaler = (
                        MinMaxScaler()
                        if norm_strategy == "Min-Max Scaling"
                        else StandardScaler()
                    )
                    df_norm = df.copy()
                    df_norm[selected_cols] = scaler.fit_transform(df[selected_cols])
                    set_processed_df(df_norm)
                    notify_after_rerun(
                        f"{norm_strategy} applied to {len(selected_cols)} column(s)."
                    )
                    st.rerun()

    with t_viz:
        render_visualisation(df, num_cols)


def render_visualisation(df: pd.DataFrame, num_cols: list):
    if num_cols:
        col_v1, col_v2 = st.columns([1, 3])
        with col_v1:
            vis_type = st.selectbox(
                "Plot type",
                ["Boxplot", "Scatter Plot", "Histogram", "Correlation Heatmap"],
            )
        with col_v2:
            if vis_type == "Boxplot":
                plot_col = st.selectbox("Column", num_cols)
                if st.button("Generate"):
                    st.session_state.prep_viz = {"type": "boxplot", "col": plot_col}

            elif vis_type == "Scatter Plot":
                cx = st.selectbox("X axis", num_cols, index=0)
                cy = st.selectbox("Y axis", num_cols, index=min(1, len(num_cols) - 1))
                if st.button("Generate"):
                    st.session_state.prep_viz = {"type": "scatter", "cx": cx, "cy": cy}

            elif vis_type == "Histogram":
                hcol = st.selectbox("Column", num_cols)
                if st.button("Generate"):
                    st.session_state.prep_viz = {"type": "histogram", "col": hcol}

            elif vis_type == "Correlation Heatmap":
                if st.button("Generate"):
                    st.session_state.prep_viz = {"type": "heatmap"}

        # Always render last generated chart from state
        _viz = st.session_state.prep_viz
        if _viz is not None:
            _vtype = _viz["type"]
            if _vtype == "boxplot" and _viz["col"] in df.columns:
                fig, ax = make_chart_fig(figsize=(7, 3.5))
                sns.boxplot(
                    x=df[_viz["col"]],
                    ax=ax,
                    color=PALETTE[0],
                    flierprops=dict(
                        marker="o", markerfacecolor=PALETTE[1], markersize=4
                    ),
                )
                ax.set_title(f"Boxplot of {_viz['col']}", fontweight="bold")
                st.pyplot(fig)

            elif (
                _vtype == "scatter"
                and _viz["cx"] in df.columns
                and _viz["cy"] in df.columns
            ):
                fig, ax = make_chart_fig(figsize=(7, 4))
                sns.scatterplot(
                    x=df[_viz["cx"]],
                    y=df[_viz["cy"]],
                    ax=ax,
                    color=PALETTE[0],
                    alpha=0.7,
                    edgecolors="white",
                    s=50,
                )
                ax.set_title(f"{_viz['cx']} vs {_viz['cy']}", fontweight="bold")
                st.pyplot(fig)

            elif _vtype == "histogram" and _viz["col"] in df.columns:
                fig, ax = make_chart_fig(figsize=(7, 3.5))
                sns.histplot(
                    df[_viz["col"]],
                    ax=ax,
                    kde=True,
                    color=PALETTE[0],
                    edgecolor="white",
                )
                ax.set_title(f"Distribution of {_viz['col']}", fontweight="bold")
                st.pyplot(fig)

            elif _vtype == "heatmap":
                fig, ax = make_chart_fig(figsize=(8, 6))
                sns.heatmap(
                    df[num_cols].corr(),
                    ax=ax,
                    cmap="coolwarm",
                    annot=len(num_cols) <= 12,
                    fmt=".2f",
                    linewidths=0.5,
                    square=True,
                    cbar_kws={"shrink": 0.8},
                )
                ax.set_title("Correlation Matrix", fontweight="bold", pad=10)
                st.pyplot(fig)
    else:
        st.info("No numeric columns available.")


# ═══════════════════════════════════════════════════════════════════
# VOLET 2: CLUSTERING
# ═══════════════════════════════════════════════════════════════════
def render_clustering():
    if st.session_state.processed_df is None:
        st.info("Load and preprocess data in the **Preprocessing** tab first.")
        return

    df = st.session_state.processed_df
    num_df_raw = df.select_dtypes(include=[np.number]).dropna()

    if num_df_raw.empty or len(num_df_raw) < 4:
        st.warning("Need at least 4 numeric rows for clustering.")
        return

    X_clust = num_df_raw.to_numpy(dtype=float)
    max_k = min(10, len(X_clust) - 1)
    ALGOS = ["K-Means", "K-Medoids", "AGNES", "DIANA", "DBSCAN", "DENCLUE"]

    # ── Elbow Curve (first, it suggests the best k) ──
    section("01", "Elbow Curve & Suggested k")

    _x_hash = (X_clust.shape, float(X_clust.sum()))
    _need_recompute = (
        st.session_state.elbow_distortions is None
        or st.session_state.elbow_X_hash != _x_hash
    )

    col_eb1, col_eb2 = st.columns([1, 3])
    with col_eb1:
        _btn_elbow = st.button("Recompute elbow", help="Recompute inertia for k = 1…K")

    if _need_recompute or _btn_elbow:
        with st.spinner("Computing elbow curve…", show_time=True):
            distortions = []
            for _k in range(1, max_k + 1):
                _km = KMeans(n_clusters=_k, random_state=42, n_init="auto").fit(X_clust)
                distortions.append(_km.inertia_)
            st.session_state.elbow_distortions = distortions
            st.session_state.elbow_max_k = max_k
            st.session_state.elbow_X_hash = _x_hash
            st.session_state.elbow_suggested_k = find_elbow_k(distortions)

    _Ks = list(range(1, st.session_state.elbow_max_k + 1))
    _dist = st.session_state.elbow_distortions
    _best_k = int(st.session_state.elbow_suggested_k)

    cm_eb1, cm_eb2, cm_eb3 = st.columns(3)
    cm_eb1.metric("Suggested k", _best_k)
    cm_eb2.metric(f"Inertia at k={_best_k}", f"{_dist[_best_k - 1]:,.2f}")
    cm_eb3.metric("k range tested", f"1 – {st.session_state.elbow_max_k}")

    fig_el, ax_el = make_chart_fig(figsize=(8, 3.8))
    ax_el.plot(
        _Ks,
        _dist,
        "o-",
        color=PALETTE[0],
        linewidth=2.5,
        markersize=7,
        markerfacecolor=PALETTE[1],
    )
    ax_el.fill_between(_Ks, _dist, alpha=0.08, color=PALETTE[0])
    ax_el.axvline(
        _best_k,
        color=PALETTE[2],
        linestyle="--",
        linewidth=2,
        label=f"Suggested k = {_best_k}",
    )
    ax_el.scatter(
        [_best_k],
        [_dist[_best_k - 1]],
        s=180,
        facecolor="none",
        edgecolor=PALETTE[2],
        linewidth=2.5,
        zorder=5,
    )
    ax_el.set_xlabel("k", fontsize=11)
    ax_el.set_ylabel("Inertia", fontsize=11)
    ax_el.set_title("Elbow Method: optimal k", fontsize=13, fontweight="bold")
    ax_el.legend(loc="upper right", fontsize=10, framealpha=0.85)
    ax_el.grid(True, linestyle="--", alpha=0.4)
    fig_el.tight_layout()
    st.pyplot(fig_el)

    with st.expander("Inertia values per k", expanded=False):
        _inertia_df = pd.DataFrame(
            {
                "k": _Ks,
                "Inertia": [f"{v:,.4f}" for v in _dist],
                "Δ Inertia": ["-"]
                + [f"{_dist[i] - _dist[i - 1]:,.4f}" for i in range(1, len(_dist))],
            }
        )
        st.dataframe(_inertia_df, hide_index=True, width="stretch")

    st.divider()

    # ── Algorithm Selection ──
    section("02", "Configuration")

    col_a1, col_a2 = st.columns([1, 2])
    with col_a1:
        algo = st.selectbox("Algorithm", ALGOS)

    _default_k = min(_best_k, max_k)

    # Per-algorithm parameters
    with col_a2:
        if algo in ("K-Means", "K-Medoids", "DIANA"):
            k_value = st.slider(
                "Number of clusters k",
                2,
                max(2, max_k),
                _default_k,
                help=f"Default = {_best_k} (from elbow curve)",
            )

        elif algo == "AGNES":
            col_ag1, col_ag2 = st.columns(2)
            with col_ag1:
                k_value = st.slider(
                    "Number of clusters k",
                    2,
                    max(2, max_k),
                    _default_k,
                    help=f"Default = {_best_k} (from elbow curve)",
                )
            with col_ag2:
                agnes_linkage = st.selectbox(
                    "Linkage", ["ward", "complete", "average", "single"]
                )

        elif algo == "DBSCAN":
            col_db1, col_db2 = st.columns(2)
            with col_db1:
                eps_val = st.number_input(
                    "ε (eps)", min_value=0.01, value=0.5, step=0.05, format="%.2f"
                )
            with col_db2:
                min_samp = st.slider("min_samples", 2, 20, 5)

        elif algo == "DENCLUE":
            col_dc1, col_dc2 = st.columns(2)
            with col_dc1:
                sigma_val = st.number_input(
                    "σ (bandwidth)", min_value=0.01, value=1.0, step=0.1, format="%.2f"
                )
            with col_dc2:
                tol_val = st.number_input(
                    "Convergence tolerance",
                    min_value=1e-6,
                    value=1e-4,
                    step=1e-5,
                    format="%.6f",
                )

    st.divider()

    # ── Dendrogram (hierarchical methods) ──
    if algo in ("AGNES", "DIANA"):
        if st.button("Show Dendrogram"):
            with st.spinner("Computing dendrogram…", show_time=True):
                _sample = (
                    X_clust
                    if len(X_clust) <= 200
                    else X_clust[np.random.choice(len(X_clust), 200, replace=False)]
                )
                _lm = agnes_linkage if algo == "AGNES" else "ward"
                st.session_state.dendro_Z = scipy_linkage(_sample, method=_lm)
                st.session_state.dendro_title = f"Dendrogram ({algo}, linkage={_lm})"

    if st.session_state.dendro_Z is not None:
        section("03", "Dendrogram")
        _Z = st.session_state.dendro_Z
        fig_dg, ax_dg = make_chart_fig(figsize=(10, 4))
        dendrogram(
            _Z,
            ax=ax_dg,
            truncate_mode="lastp",
            p=20,
            leaf_rotation=45,
            leaf_font_size=9,
            color_threshold=0.7 * max(_Z[:, 2]),
            above_threshold_color="#94A3B8",
        )
        ax_dg.set_title(st.session_state.dendro_title, fontsize=12, fontweight="bold")
        ax_dg.set_xlabel("Sample index / cluster size", fontsize=10)
        ax_dg.set_ylabel("Distance", fontsize=10)
        fig_dg.tight_layout()
        st.pyplot(fig_dg)

    st.divider()

    # ── Run Clustering ──
    section("04", "Run & Evaluate")

    if st.button("Run Clustering", type="primary"):
        with st.spinner(f"Running {algo}…", show_time=True):
            try:
                if algo == "K-Means":
                    labels = KMeans(
                        n_clusters=k_value, random_state=42, n_init="auto"
                    ).fit_predict(X_clust)
                elif algo == "K-Medoids":
                    if KMedoids is None:
                        st.error("Install `scikit-learn-extra` to use K-Medoids.")
                        return
                    labels = KMedoids(n_clusters=k_value, random_state=42).fit_predict(
                        X_clust
                    )
                elif algo == "AGNES":
                    labels = AgglomerativeClustering(
                        n_clusters=k_value, linkage=agnes_linkage
                    ).fit_predict(X_clust)
                elif algo == "DIANA":
                    labels = diana_clustering(X_clust, n_clusters=k_value)
                elif algo == "DBSCAN":
                    labels = DBSCAN(eps=eps_val, min_samples=min_samp).fit_predict(
                        X_clust
                    )
                elif algo == "DENCLUE":
                    labels = denclue_clustering(X_clust, sigma=sigma_val, tol=tol_val)
            except Exception as exc:
                st.error(f"Clustering failed: {exc}")
                return

        _n_comp = min(2, min(X_clust.shape))
        if _n_comp < 2:
            _comp2d = np.column_stack([X_clust[:, 0], np.zeros(len(X_clust))])
        else:
            _comp2d = PCA(n_components=2).fit_transform(X_clust)

        st.session_state.clust_labels = labels
        st.session_state.clust_comp2d = _comp2d
        st.session_state.clust_algo = algo

    # Always render results from session state so they persist across reruns
    if st.session_state.clust_labels is not None:
        labels = st.session_state.clust_labels
        comp2d = st.session_state.clust_comp2d
        s_algo = st.session_state.clust_algo

        n_found = len(np.unique(labels[labels != -1]))
        n_noise = int((labels == -1).sum())

        cm1, cm2, cm3 = st.columns(3)
        cm1.metric("Clusters found", n_found)
        cm2.metric("Algorithm", s_algo)
        cm2.metric("Noise points", n_noise)

        sil = silhouette_or_none(X_clust, labels)
        cm3.metric("Silhouette Score", "N/A" if sil is None else f"{sil:.4f}")
        if n_found > 1 and n_found == len(labels) - n_noise:
            st.warning(
                "Every point ended up in its own cluster, so the silhouette is "
                "undefined. The parameters do not match the scale of the data: "
                "for DENCLUE increase σ, for DBSCAN increase ε, or normalise "
                "the data first."
            )

        st.divider()
        section("05", f"Cluster Visualisation: {s_algo} (PCA)")
        st.pyplot(plot_clusters(comp2d, labels, f"{s_algo}: Cluster Projection (PCA)"))

        st.divider()
        section("06", "Cluster Composition")
        size_data = (
            pd.Series(labels)
            .value_counts()
            .sort_index()
            .rename_axis("Cluster")
            .reset_index(name="Size")
        )
        if len(size_data) > CLUSTER_BARS_MAX:
            st.caption(
                f"{len(size_data):,} clusters: only the {CLUSTER_BARS_MAX} largest are drawn."
            )
            size_data = size_data.nlargest(CLUSTER_BARS_MAX, "Size", keep="first")
        size_data["Cluster"] = size_data["Cluster"].apply(
            lambda x: "Noise" if x == -1 else f"C{x}"
        )
        fig2, ax2 = make_chart_fig(figsize=(max(4, len(size_data) * 0.9), 3.5))
        _colors = [PALETTE[i % len(PALETTE)] for i in range(len(size_data))]
        _bars = ax2.bar(
            size_data["Cluster"],
            size_data["Size"],
            color=_colors,
            edgecolor="white",
            linewidth=1.2,
            width=0.6,
        )
        for bar, val in zip(_bars, size_data["Size"]):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                str(val),
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax2.set_title("Points per Cluster", fontweight="bold")
        ax2.set_ylabel("Count")
        ax2.set_ylim(0, size_data["Size"].max() * 1.15)
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        fig2.tight_layout()
        st.pyplot(fig2)

    # ── Compare All Algorithms (3x2 grid) ──
    st.divider()
    section("07", "Compare All Algorithms")

    _cmp_k_default = locals().get("k_value", min(3, max_k))
    _cmp_link_default = locals().get("agnes_linkage", "ward")
    _cmp_eps_default = float(locals().get("eps_val", 0.5))
    _cmp_ms_default = int(locals().get("min_samp", 5))
    _cmp_sigma_default = float(locals().get("sigma_val", 1.0))

    col_c1, col_c2, col_c3, col_c4 = st.columns(4)
    with col_c1:
        cmp_k = st.slider(
            "k (centroid/hier.)", 2, max(2, max_k), _cmp_k_default, key="cmp_k"
        )
    with col_c2:
        cmp_link = st.selectbox(
            "AGNES linkage",
            ["ward", "complete", "average", "single"],
            index=["ward", "complete", "average", "single"].index(_cmp_link_default),
            key="cmp_link",
        )
    with col_c3:
        cmp_eps = st.number_input(
            "DBSCAN ε",
            min_value=0.01,
            value=_cmp_eps_default,
            step=0.05,
            format="%.2f",
            key="cmp_eps",
        )
        cmp_ms = st.slider("DBSCAN min_samples", 2, 20, _cmp_ms_default, key="cmp_ms")
    with col_c4:
        cmp_sigma = st.number_input(
            "DENCLUE σ",
            min_value=0.01,
            value=_cmp_sigma_default,
            step=0.1,
            format="%.2f",
            key="cmp_sigma",
        )

    if st.button("Compare All Algorithms", type="primary"):
        _start = time.perf_counter()
        with st.status(f"Running {len(ALGOS)} algorithms…", expanded=True) as _status:
            _bar = st.progress(0.0)
            _results: dict[str, np.ndarray | None] = {}
            _n_comp = min(2, min(X_clust.shape))
            if _n_comp < 2:
                _comp2d_all = np.column_stack([X_clust[:, 0], np.zeros(len(X_clust))])
            else:
                _comp2d_all = PCA(n_components=2).fit_transform(X_clust)

            for _i, _name in enumerate(ALGOS):
                _bar.progress(
                    _i / len(ALGOS), text=f"{_i + 1}/{len(ALGOS)} · running {_name}…"
                )
                _t = time.perf_counter()
                try:
                    if _name == "K-Means":
                        _lbl = KMeans(
                            n_clusters=cmp_k, random_state=42, n_init="auto"
                        ).fit_predict(X_clust)
                    elif _name == "K-Medoids":
                        _lbl = (
                            None
                            if KMedoids is None
                            else KMedoids(
                                n_clusters=cmp_k, random_state=42
                            ).fit_predict(X_clust)
                        )
                    elif _name == "AGNES":
                        _lbl = AgglomerativeClustering(
                            n_clusters=cmp_k, linkage=cmp_link
                        ).fit_predict(X_clust)
                    elif _name == "DIANA":
                        _lbl = diana_clustering(X_clust, n_clusters=cmp_k)
                    elif _name == "DBSCAN":
                        _lbl = DBSCAN(eps=cmp_eps, min_samples=cmp_ms).fit_predict(
                            X_clust
                        )
                    elif _name == "DENCLUE":
                        _lbl = denclue_clustering(X_clust, sigma=cmp_sigma)
                except Exception as _e:
                    _lbl = None
                    st.markdown(f"❌ {_name}: failed ({_e}), {elapsed(_t)}")
                else:
                    _mark = "⏭️" if _lbl is None else "✅"
                    st.markdown(f"{_mark} {_name}: {elapsed(_t)}")
                _results[_name] = _lbl
            _bar.empty()
            _status.update(
                label=f"Ran {len(ALGOS)} algorithms in {elapsed(_start)}",
                state="complete",
                expanded=False,
            )

            st.session_state.compare_results = _results
            st.session_state.compare_comp2d = _comp2d_all

    if st.session_state.compare_results is not None:
        _results = st.session_state.compare_results
        _comp2d_all = st.session_state.compare_comp2d

        fig_grid, axes = make_chart_fig(nrows=3, ncols=2, figsize=(13, 14))
        axes_flat = axes.flatten()

        for i, _name in enumerate(ALGOS):
            ax_g = axes_flat[i]
            _lbl = _results.get(_name)
            if _lbl is None:
                ax_g.text(
                    0.5,
                    0.5,
                    f"{_name}\n(unavailable)",
                    ha="center",
                    va="center",
                    transform=ax_g.transAxes,
                    fontsize=12,
                    color="#9CA3AF",
                    fontweight="bold",
                )
                ax_g.set_xticks([])
                ax_g.set_yticks([])
                for spine in ax_g.spines.values():
                    spine.set_color("#E5E7EB")
                continue

            _unique = np.unique(_lbl)
            if len(_unique) > len(PALETTE):
                # thousands of clusters: one scatter call, a colour per point
                _clr = np.array(PALETTE)[np.searchsorted(_unique, _lbl) % len(PALETTE)]
                _clr[_lbl == -1] = "#94A3B8"  # noise
                ax_g.scatter(_comp2d_all[:, 0], _comp2d_all[:, 1], c=_clr, s=22)
            else:
                for j, uid in enumerate(_unique):
                    mask = _lbl == uid
                    lbl_txt = "Noise" if uid == -1 else f"C{uid}"
                    clr = "#94A3B8" if uid == -1 else PALETTE[j % len(PALETTE)]
                    ax_g.scatter(
                        _comp2d_all[mask, 0],
                        _comp2d_all[mask, 1],
                        c=clr,
                        label=lbl_txt,
                        s=22,
                        alpha=0.85,
                        edgecolors="white",
                        linewidths=0.3,
                    )

            _valid = _lbl != -1
            _n_cl = len(np.unique(_lbl[_valid]))
            _sil = silhouette_or_none(X_clust, _lbl)
            _sil_txt = "" if _sil is None else f"  ·  Silhouette = {_sil:.3f}"
            ax_g.set_title(
                f"{_name}  ·  {_n_cl} clusters{_sil_txt}",
                fontsize=11,
                fontweight="bold",
            )
            ax_g.set_xlabel("PC 1", fontsize=9)
            ax_g.set_ylabel("PC 2", fontsize=9)
            if 0 < len(_unique) <= 12:
                ax_g.legend(loc="best", fontsize=7, framealpha=0.85)
            ax_g.grid(True, linestyle="--", alpha=0.4)

        fig_grid.tight_layout()
        st.pyplot(fig_grid)


# ═══════════════════════════════════════════════════════════════════
# VOLET 3: SUPERVISED LEARNING
# ═══════════════════════════════════════════════════════════════════
def render_supervised():
    if st.session_state.processed_df is None:
        st.info("Load and preprocess data in the **Preprocessing** tab first.")
        return
    # Classification returns early until a split exists; regression has its own
    # target and split, so it is rendered independently.
    render_classification(st.session_state.processed_df)
    render_regression(st.session_state.processed_df)


def render_regression(df: pd.DataFrame):
    """TP4: simple and multiple linear regression on a continuous target."""
    st.divider()
    section("REG", "Linear Regression (Simple & Multiple)")
    st.caption(
        "Continuous target, its own train/test split. Simple regression uses one variable "
        "(least-squares formulas), multiple regression all numeric variables (normal equations)."
    )
    numeric = [
        c for c in df.columns if is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])
    ]
    targets = [c for c in numeric if df[c].nunique() > 2]
    if not targets or len(numeric) < 2:
        st.info(
            "Linear regression needs a continuous target and at least one other numeric column."
        )
        return

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        target = st.selectbox("Regression target", targets, index=len(targets) - 1)
    features = [c for c in numeric if c != target]
    corr = df[features].corrwith(df[target]).abs().fillna(0)
    with c2:
        simple_feature = st.selectbox(
            "Simple regression variable",
            features,
            index=features.index(corr.idxmax()),
            help="Default: the variable most correlated with the target",
        )
    with c3:
        test_size = st.slider("Regression test %", 10, 50, 20) / 100

    if st.button("Fit Regression", type="primary"):
        st.session_state.reg_results = None
        data = df.dropna(subset=[target])
        X, y = data[features], data[target]
        n_nan = int(X.isnull().sum().sum())
        if n_nan:
            st.error(
                f"Feature columns contain **{n_nan}** missing values. "
                "Handle them in **Preprocessing → Cleaning** first."
            )
            return
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        try:
            with st.spinner("Fitting regression…", show_time=True):
                res = fit_linear_regression(
                    X_tr, y_tr, X_te, y_te, simple_feature=simple_feature
                )
        except NotApplicableError as e:
            st.error(str(e))
            return
        res["target"] = target
        st.session_state.reg_results = res

    if st.session_state.reg_results is not None:
        render_regression_results(st.session_state.reg_results)


def render_regression_results(res: dict):
    target, simple, multi = res["target"], res["simple"], res["multiple"]
    feat = simple["feature"]

    st.markdown(f"**Regression metrics** (target `{target}`)")
    metrics_df = pd.DataFrame(
        {
            "Simple (test)": simple["metrics_test"],
            "Multiple (test)": multi["metrics_test"],
            "Simple (train)": simple["metrics_train"],
            "Multiple (train)": multi["metrics_train"],
        }
    ).T
    st.dataframe(metrics_df.style.format("{:.3f}"), width="stretch")

    terms = " ".join(
        f"{c:+.3f}×{n}" for n, c in multi["coefficients"]["Coefficient"].items()
    )
    st.markdown(
        f"**Simple:** `{target} = {simple['slope']:.3f} × {feat} {simple['intercept']:+.3f}`"
    )
    st.markdown(f"**Multiple:** `{target} = {multi['intercept']:.3f} {terms}`")
    st.caption(
        f"Formulas vs scikit-learn: max gap {simple['sklearn_gap']:.1e} (simple), "
        f"{multi['sklearn_gap']:.1e} (multiple). Pearson r({feat}, {target}) = "
        f"{simple['pearson_r']:.3f} (p = {simple['pearson_p']:.1e}), r² = {simple['pearson_r'] ** 2:.3f}."
    )

    # simple regression line
    fig, ax = make_chart_fig(figsize=(8, 4))
    ax.scatter(
        res["x_simple_train"],
        res["y_train"],
        s=14,
        alpha=0.5,
        color=PALETTE[1],
        label="train",
    )
    ax.scatter(
        res["x_simple_test"],
        res["y_test"],
        s=18,
        alpha=0.8,
        marker="^",
        color=PALETTE[2],
        label="test",
    )
    xs = np.linspace(
        min(res["x_simple_train"].min(), res["x_simple_test"].min()),
        max(res["x_simple_train"].max(), res["x_simple_test"].max()),
        100,
    )
    ax.plot(
        xs,
        simple["slope"] * xs + simple["intercept"],
        color=PALETTE[0],
        linewidth=2.5,
        label=f"Y = {simple['slope']:.2f} X {simple['intercept']:+.2f}",
    )
    ax.set_xlabel(feat)
    ax.set_ylabel(target)
    ax.set_title(f"Simple linear regression: {target} vs {feat}", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    st.pyplot(fig)

    # multiple regression coefficients
    st.markdown(
        "**Multiple regression coefficients** (sorted by |standardized coefficient|)"
    )
    table = multi["coefficients"]
    st.dataframe(
        table.style.format(
            {
                "Coefficient": "{:.4f}",
                "Standardized": "{:.4f}",
                "Std. error": "{:.4f}",
                "t": "{:.3f}",
                "p-value": "{:.4f}",
            }
        ),
        width="stretch",
    )
    fig, ax = make_chart_fig(figsize=(8, max(3, len(table) * 0.4)))
    colors = [PALETTE[0] if v < 0 else PALETTE[1] for v in table["Standardized"]]
    ax.barh(table.index, table["Standardized"], color=colors)
    for pos, (val, sig) in enumerate(zip(table["Standardized"], table["Significant"])):
        if sig:
            ax.text(
                val,
                pos,
                " *",
                va="center",
                ha="left" if val >= 0 else "right",
                fontsize=14,
            )
    ax.axvline(0, color="#1E293B", linewidth=0.8)
    ax.invert_yaxis()
    ax.set_xlabel(f"Effect on {target} for +1 standard deviation")
    ax.set_title("Standardized coefficients (* : p < 0.05)", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)

    # predicted vs actual
    fig, axes = make_chart_fig(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
    bounds = [res["y_test"].min(), res["y_test"].max()]
    for ax, pred, title in zip(
        axes,
        [simple["pred_test"], multi["pred_test"]],
        [f"Simple ({feat})", f"Multiple ({len(table)} variables)"],
    ):
        ax.scatter(res["y_test"], pred, s=18, alpha=0.7, color=PALETTE[1])
        ax.plot(
            bounds, bounds, color=PALETTE[0], linestyle="--", label="perfect prediction"
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(f"Actual {target}")
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel(f"Predicted {target}")
    fig.suptitle("Predicted vs actual (test set)", fontweight="bold")
    fig.tight_layout()
    st.pyplot(fig)

    # classification view
    clf = res["classification"]
    st.markdown(
        f"**Classification view:** class 1 = {target} above the training median "
        f"({clf['threshold']:.4g}), same threshold applied to predictions"
    )
    st.dataframe(pd.DataFrame(clf["metrics"]).T.style.format("{:.3f}"), width="stretch")
    fig, axes = make_chart_fig(1, 2, figsize=(10, 4))
    for ax, (name, cm) in zip(axes, clf["confusion"].items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Reds",
            ax=ax,
            cbar=False,
            xticklabels=["low", "high"],
            yticklabels=["low", "high"],
        )
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    st.pyplot(fig)

    paired = res["paired"]
    st.caption(
        f"Paired tests on the same test rows: Wilcoxon on |errors| p = {paired['wilcoxon_p']:.4f}; "
        f"exact McNemar p = {paired['mcnemar_p']:.4f} (only simple right: {paired['only_simple_right']}, "
        f"only multiple right: {paired['only_multiple_right']})."
    )


def render_classification(df: pd.DataFrame):
    # ── Partitioning ──
    section("01", "Dataset Partitioning")
    col_p1, col_p2 = st.columns([2, 1])
    with col_p1:
        # Last column by default: the usual place for the label in a CSV.
        target_col = st.selectbox(
            "Target column", df.columns, index=len(df.columns) - 1
        )
    with col_p2:
        test_size = st.slider("Test set %", 10, 50, 20) / 100

    # Detect target type immediately so the UI can react before the button is clicked.
    # A numeric column with many distinct values is treated as continuous even when
    # every value is a whole number (e.g. 151.0, 75.0): type_of_target would call
    # that "multiclass" and we would train on hundreds of one-row classes.
    _y_raw = df[target_col].dropna()
    if _y_raw.empty:
        st.error(f"**'{target_col}'** has no values. Choose another target column.")
        return
    _is_num = is_numeric_dtype(_y_raw) and not is_bool_dtype(_y_raw)
    _is_cont = _is_num and (
        type_of_target(_y_raw) in ("continuous", "continuous-multioutput")
        or _y_raw.nunique() > MAX_CLASSES
    )

    # Quick target summary
    _ti1, _ti2, _ti3 = st.columns(3)
    _ti1.metric("Unique values", int(df[target_col].nunique()))
    _ti2.metric("dtype", str(df[target_col].dtype))
    _ti3.metric("Missing", int(df[target_col].isnull().sum()))

    # Binning panel, only shown for continuous columns
    _bin_cfg = None
    if _is_cont:
        st.warning(
            f"**'{target_col}'** is a continuous variable. "
            "Configure discretization below to turn it into class labels."
        )
        with st.expander("Discretize into classes", expanded=True):
            _bc1, _bc2, _bc3 = st.columns(3)
            _n_bins = _bc1.slider("Number of classes", 2, 10, 3)
            _bin_method = _bc2.selectbox(
                "Strategy", ["Quantile (equal frequency)", "Equal width"]
            )
            _label_style = _bc3.selectbox(
                "Label style", ["Text  (Low / Medium / High…)", "Numeric  (0 / 1 / 2…)"]
            )
            _bin_cfg = {"n": _n_bins, "method": _bin_method, "labels": _label_style}

    if st.button("Split Dataset", type="primary"):
        # Rows without a label cannot be used for supervised learning.
        _data = df.dropna(subset=[target_col])
        _n_dropped = len(df) - len(_data)
        _X = pd.get_dummies(_data.drop(columns=[target_col]))
        _y = _data[target_col].copy()

        _n_feat_nan = int(_X.isnull().sum().sum())
        if _n_feat_nan:
            st.error(
                f"Feature columns contain **{_n_feat_nan}** missing values. "
                "Handle them in **Preprocessing → Cleaning** before splitting."
            )
            return
        if _n_dropped:
            st.info(f"Ignored **{_n_dropped}** row(s) with a missing target value.")

        # Apply binning when needed
        if _bin_cfg is not None:
            _nb = _bin_cfg["n"]
            try:
                if _bin_cfg["method"] == "Quantile (equal frequency)":
                    _y = pd.qcut(_y, q=_nb, labels=False, duplicates="drop")
                else:
                    _y = pd.cut(_y, bins=_nb, labels=False)
            except Exception as _e:
                st.error(
                    f"Binning failed: {_e}. Try fewer classes or a different strategy."
                )
                return

            _actual = int(_y.nunique())
            if _actual < 2:
                st.error("Binning produced fewer than 2 classes. Try fewer bins.")
                return

            if "Text" in _bin_cfg["labels"]:
                _y = _y.map(dict(enumerate(bin_label_names(_actual))))

            _y = _y.astype(str)
            st.info(
                f"Discretized **'{target_col}'** into **{_actual} classes**: "
                + ", ".join(f"`{v}`" for v in sorted(_y.unique()))
            )

        if _y.nunique(dropna=True) < 2:
            st.error("Target column must have at least 2 distinct classes.")
            return

        _use_strat = _y.value_counts().min() >= 2
        _X_tr, _X_te, _y_tr, _y_te = train_test_split(
            _X,
            _y,
            test_size=test_size,
            random_state=42,
            stratify=_y if _use_strat else None,
        )
        st.session_state.X_train = _X_tr
        st.session_state.X_test = _X_te
        # Features before one-hot encoding: C4.5 branches once per category.
        st.session_state.X_raw = _data.drop(columns=[target_col])
        st.session_state.y_train = _y_tr
        st.session_state.y_test = _y_te
        st.session_state.comparison_df = None
        st.session_state.single_model_results = None
        st.success("Dataset split successfully.")

    # Always show split stats if they exist
    if st.session_state.X_train is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Train samples", len(st.session_state.X_train))
        c2.metric("Test samples", len(st.session_state.X_test))
        c3.metric("Features", st.session_state.X_train.shape[1])
    else:
        st.info("Configure partitioning and click **Split Dataset** to continue.")
        return

    st.divider()

    # ── Model Comparison ──
    section("02", "Model Comparison")
    st.caption("Train every classifier at once and rank them by F1-Score.")

    if st.button("Compare All Models", type="primary"):
        _X_tr = st.session_state.X_train
        _X_te = st.session_state.X_test
        _y_tr = st.session_state.y_train
        _y_te = st.session_state.y_test
        _results, _skipped = [], {}
        _start = time.perf_counter()
        _n = len(CLASSIFIERS)
        with st.status(f"Training {_n} models…", expanded=True) as _status:
            _bar = st.progress(0.0)
            for _i, _name in enumerate(CLASSIFIERS):
                _bar.progress(_i / _n, text=f"{_i + 1}/{_n} · training {_name}…")
                _t = time.perf_counter()
                try:
                    _yp, _, _extras = train_classifier(
                        _name, _X_tr, _y_tr, _X_te, _y_te, st.session_state.X_raw
                    )
                except NotApplicableError as _e:
                    _skipped[_name] = str(_e)
                    st.markdown(f"⏭️ {_name}: skipped, {elapsed(_t)}")
                    continue
                st.markdown(f"✅ {_name}: {elapsed(_t)}")
                _label = f"k-NN (k={_extras['best_k']})" if _name == "k-NN" else _name
                _results.append({"Model": _label, **classification_metrics(_y_te, _yp)})
            _bar.empty()
            _status.update(
                label=f"Trained {_n} models in {elapsed(_start)}",
                state="complete",
                expanded=False,
            )
        _comp_df = (
            pd.DataFrame(_results)
            .sort_values("F1-Score", ascending=False)
            .reset_index(drop=True)
        )
        st.session_state.comparison_df = _comp_df
        st.session_state.comparison_skipped = _skipped

    if st.session_state.comparison_df is not None:
        _cdf = st.session_state.comparison_df
        _best = _cdf.iloc[0]
        for _name, _why in (st.session_state.comparison_skipped or {}).items():
            st.warning(f"**{_name}** skipped: {_why}")
        _medals = ["🥇", "🥈", "🥉"]

        st.markdown(
            f"**Best model:** {_medals[0]} **{_best['Model']}**, "
            f"F1 = **{_best['F1-Score']:.2%}**"
        )

        # Ranked table with percentage formatting
        _disp = _cdf.copy()
        _disp.insert(
            0, "Rank", [_medals[i] if i < 3 else str(i + 1) for i in range(len(_disp))]
        )
        for _col in ["Accuracy", "Precision", "Recall", "F1-Score"]:
            _disp[_col] = _disp[_col].apply(lambda v: f"{v:.2%}")
        st.dataframe(_disp, hide_index=True, width="stretch")

        # Grouped bar chart
        _metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
        _x = np.arange(len(_metrics_names))
        _w = 0.8 / len(_cdf)
        fig_cmp, ax_cmp = make_chart_fig(figsize=(9, 4.5))
        for _i, (_, _row) in enumerate(_cdf.iterrows()):
            _vals = [
                _row["Accuracy"],
                _row["Precision"],
                _row["Recall"],
                _row["F1-Score"],
            ]
            _b = ax_cmp.bar(
                _x + _i * _w,
                _vals,
                _w - 0.02,
                label=_row["Model"],
                color=PALETTE[_i % len(PALETTE)],
                alpha=0.88,
                edgecolor="white",
                linewidth=0.8,
            )
        ax_cmp.set_xticks(_x + _w * (len(_cdf) - 1) / 2)
        ax_cmp.set_xticklabels(_metrics_names, fontsize=10)
        ax_cmp.set_ylabel("Score", fontsize=10)
        ax_cmp.set_ylim(0, 1.18)
        ax_cmp.set_title(
            "Model Comparison: All Metrics", fontsize=13, fontweight="bold"
        )
        ax_cmp.legend(fontsize=9, framealpha=0.85, loc="lower right")
        ax_cmp.grid(axis="y", linestyle="--", alpha=0.4)
        for _container in ax_cmp.containers:
            ax_cmp.bar_label(
                _container, fmt="%.2f", fontsize=7.5, padding=2, fontweight="bold"
            )
        fig_cmp.tight_layout()
        st.pyplot(fig_cmp)

    st.divider()

    # ── Single Model: Detailed Analysis ──
    section("03", "Single Model: Detailed Analysis")
    col_m1, _ = st.columns([1, 2])
    with col_m1:
        model_type = st.selectbox("Model", CLASSIFIERS)

    if st.button("Train & Evaluate", type="primary"):
        _X_tr = st.session_state.X_train
        _X_te = st.session_state.X_test
        _y_tr = st.session_state.y_train
        _y_te = st.session_state.y_test
        try:
            with st.spinner(f"Training {model_type}…", show_time=True):
                _yp, _clf, _extras = train_classifier(
                    model_type, _X_tr, _y_tr, _X_te, _y_te, st.session_state.X_raw
                )
        except NotApplicableError as _e:
            st.session_state.single_model_results = None
            st.error(str(_e))
            return

        _avg = "weighted"
        st.session_state.single_model_results = {
            **_extras,
            "model_type": model_type,
            "y_pred": _yp.tolist(),
            "y_test": _y_te.tolist(),
            "y_train": _y_tr.tolist(),
            "feat_importances": (
                _clf.feature_importances_.tolist()
                if hasattr(_clf, "feature_importances_")
                else None
            ),
            "feat_names": list(_X_tr.columns),
            "accuracy": accuracy_score(_y_te, _yp),
            "precision": precision_score(_y_te, _yp, average=_avg, zero_division=0),
            "recall": recall_score(_y_te, _yp, average=_avg, zero_division=0),
            "f1": f1_score(_y_te, _yp, average=_avg, zero_division=0),
        }

    # Always render single-model results from session state
    if st.session_state.single_model_results is not None:
        _res = st.session_state.single_model_results

        st.divider()
        section("04", f"Evaluation: {_res['model_type']}")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Accuracy", f"{_res['accuracy']:.2%}")
        e2.metric("Precision", f"{_res['precision']:.2%}")
        e3.metric("Recall", f"{_res['recall']:.2%}")
        e4.metric("F1-Score", f"{_res['f1']:.2%}")

        if "knn_sweep" in _res:
            render_knn_sweep(_res["knn_sweep"], _res["best_k"])
        if "nb_comparison" in _res:
            render_nb_comparison(_res["nb_comparison"])
        if "c45_stats" in _res:
            render_c45(_res["c45_stats"], _res["c45_tree"])
        if "mlp_info" in _res:
            render_mlp(_res["mlp_info"], _res["mlp_proba"])
        if "cart_stats" in _res:
            render_cart(
                _res["cart_stats"],
                _res["cart_path"],
                _res["cart_tree"],
                _res["feat_names"],
            )

        st.divider()
        section("05", "Confusion Matrix")
        _labels_cm = order_class_labels(
            {str(v) for v in _res["y_train"] + _res["y_test"] + _res["y_pred"]}
        )
        _cm = confusion_matrix(
            [str(v) for v in _res["y_test"]],
            [str(v) for v in _res["y_pred"]],
            labels=_labels_cm,
        )
        _sz = len(_labels_cm)
        fig_cm, ax_cm = make_chart_fig(
            figsize=(min(10, max(5, _sz * 1.1)), min(8, max(4, _sz * 0.9)))
        )
        sns.heatmap(
            _cm,
            annot=True,
            fmt="d",
            cmap="Reds",
            ax=ax_cm,
            xticklabels=_labels_cm,
            yticklabels=_labels_cm,
            linewidths=0.5,
            linecolor="#FEE2E2",
            cbar_kws={"shrink": 0.8},
        )
        ax_cm.set_xlabel("Predicted", fontsize=11, fontweight="bold")
        ax_cm.set_ylabel("Actual", fontsize=11, fontweight="bold")
        ax_cm.set_title(
            f"Confusion Matrix: {_res['model_type']}",
            fontsize=13,
            fontweight="bold",
            pad=12,
        )
        fig_cm.tight_layout()
        # A fixed pixel width: stretched to the full page, a 2x2 matrix looked enormous.
        st.pyplot(fig_cm, width=int(min(900, 260 + 110 * _sz)))

        if _res["feat_importances"] is not None:
            st.divider()
            section("06", "Feature Importance")
            _feat_df = (
                pd.DataFrame(
                    {
                        "feature": _res["feat_names"],
                        "importance": _res["feat_importances"],
                    }
                )
                .sort_values("importance", ascending=False)
                .head(20)
            )
            fig_fi, ax_fi = make_chart_fig(figsize=(8, max(3, len(_feat_df) * 0.38)))
            _fi_colors = [PALETTE[i % len(PALETTE)] for i in range(len(_feat_df))]
            ax_fi.barh(
                _feat_df["feature"][::-1],
                _feat_df["importance"][::-1],
                color=_fi_colors[::-1],
                edgecolor="white",
                height=0.7,
            )
            ax_fi.set_xlabel("Importance", fontsize=10)
            ax_fi.set_title("Top Feature Importances", fontweight="bold")
            ax_fi.grid(axis="x", linestyle="--", alpha=0.4)
            fig_fi.tight_layout()
            st.pyplot(fig_fi)


# ── Render tabs ───────────────────────────────────────────────────────────────
# Each tab is a function so an early `return` in one tab never stops the others
# from rendering (st.stop() would halt the whole script).
with tab1:
    render_preprocessing()
with tab2:
    render_clustering()
with tab3:
    render_supervised()

# ── Sidebar ───────────────────────────────────────────────────────────────────
# Rendered last so the dataset stats reflect an upload made during this run.
with st.sidebar:
    st.markdown("### Dataset")
    if st.session_state.processed_df is not None:
        df_info = st.session_state.processed_df
        st.caption(st.session_state._last_file_id[0])
        c1, c2 = st.columns(2)
        c1.metric("Rows", f"{len(df_info):,}")
        c2.metric("Columns", len(df_info.columns))
        c1.metric("Numeric", len(df_info.select_dtypes(include=np.number).columns))
        c2.metric("Missing", int(df_info.isnull().sum().sum()))
    else:
        st.caption("No dataset loaded yet.")
    st.divider()

    st.markdown("### Algorithms")
    st.markdown(
        '<p class="dm-algos">'
        "<b>Clustering</b>K-Means, K-Medoids, AGNES, DIANA, DBSCAN, DENCLUE"
        "<b>Classification</b>k-NN, Naive Bayes (Gaussian, Multinomial), C4.5, CART, MLP, "
        "Logistic Regression, Decision Tree, Random Forest"
        "<b>Regression</b>Linear (simple, multiple)"
        "</p>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("USTHB · Fouille de Données · 2025-2026")
