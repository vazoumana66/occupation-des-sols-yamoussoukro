"""Figures du rapport (matplotlib). Couleurs de classes fixes, encodage secondaire par forme de marqueur."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .config import FIG_DIR

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
BLUE = "#2a78d6"
ORANGE = "#eb6834"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#9ec5f4", "#3987e5", "#1c5cab", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ec8f8e", "#b52f2e"])

# Libellés français des classes (ordre des codes Classes1)
FR_NAMES = {
    "Forest": "Forêt", "Coffee and Cocoa": "Café et cacao", "Rubber and Other Crops": "Hévéa et autres cultures",
    "Savannas": "Savanes", "Water Bodies": "Plans d'eau", "Wetlands": "Zones humides",
    "Human Infrastructure and Settlements": "Bâti et infrastructures", "Bare Soil and Rock Outcrops": "Sol nu et affleurements",
}


def fr(names):
    return [FR_NAMES.get(n, n) for n in names]


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 11,
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2, "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 2,
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    })


def save(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path)
    return path


# ---------------------------------------------------------------- Analyse exploratoire

def class_distribution(df, names):
    counts = df["Classes1"].value_counts().sort_index()
    labels = fr(names)
    order = np.argsort(counts.to_numpy())
    fig, ax = plt.subplots(figsize=(8, 4))
    y = np.arange(len(order))
    ax.barh(y, counts.to_numpy()[order], color=BLUE, height=0.65)
    ax.set_yticks(y, [labels[i] for i in order])
    for yi, v in zip(y, counts.to_numpy()[order]):
        ax.text(v + 6, yi, f"{v}  ({v / counts.sum():.1%})", va="center", color=INK2, fontsize=8.5)
    ax.set_xlabel("Nombre d'observations")
    ax.set_title("Distribution des classes d'occupation des sols (n = 1 000)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, counts.max() * 1.22)
    return fig


def histograms(df, cols):
    n = len(cols)
    ncols = 6
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.1 * nrows))
    for ax, c in zip(axes.flat, cols):
        ax.hist(df[c], bins=30, color=BLUE, edgecolor=SURFACE, linewidth=0.4)
        ax.set_title(c, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Histogrammes des variables numériques", x=0.01, ha="left", fontweight="semibold", color=INK)
    fig.tight_layout()
    return fig


def boxplots_by_class(df, cols, names):
    labels = fr(names)
    fig, axes = plt.subplots(2, int(np.ceil(len(cols) / 2)), figsize=(13, 6.5), sharey=False)
    for ax, c in zip(axes.flat, cols):
        data = [df.loc[df["Classes1"] == k + 1, c] for k in range(len(names))]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color=INK, linewidth=1.2))
        for patch, col in zip(bp["boxes"], CATEGORICAL):
            patch.set(facecolor=col, alpha=0.85, edgecolor=SURFACE)
        ax.set_title(c, fontsize=10)
        ax.set_xticks(range(1, len(names) + 1), [str(k + 1) for k in range(len(names))])
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(cols):]:
        ax.axis("off")
    legend = "   ".join(f"{k + 1} = {l}" for k, l in enumerate(labels))
    fig.suptitle("Distribution des principales variables par classe (code Classes1)", x=0.01, ha="left",
                 fontweight="semibold", color=INK)
    fig.text(0.01, -0.02, legend, fontsize=8, color=INK2)
    fig.tight_layout()
    return fig


def correlation_matrix(corr: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.to_numpy(), cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90)
    ax.set_yticks(range(len(corr)), corr.index)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}".replace("0.", "."), ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.7 else INK2)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Corrélation de Pearson")
    ax.set_title("Matrice de corrélation des bandes et indices spectraux")
    return fig


def scatter_pairs(df, pairs, names):
    labels = fr(names)
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.6))
    for ax, (a, b) in zip(np.atleast_1d(axes), pairs):
        # les classes rares sont tracées en dernier pour rester visibles
        for k in np.argsort(-df["Classes1"].value_counts().sort_index().to_numpy()):
            m = df["Classes1"] == k + 1
            ax.scatter(df.loc[m, a], df.loc[m, b], s=16, c=CATEGORICAL[k], marker=MARKERS[k], alpha=0.8,
                       edgecolors=SURFACE, linewidths=0.4, label=labels[k])
        ax.set_xlabel(a)
        ax.set_ylabel(b)
        ax.set_title(f"{b} en fonction de {a}")
    handles, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    order = np.argsort([labels.index(l) for l in lab])
    fig.legend([handles[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.1), markerscale=1.4)
    fig.tight_layout()
    return fig


def spectral_signatures(df, bands, names):
    labels = fr(names)
    g = df.groupby("Classes1")[bands]
    mean, std = g.mean(), g.std()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    x = np.arange(len(bands))
    ax = axes[0]
    for k in range(len(names)):
        ax.plot(x, mean.iloc[k], color=CATEGORICAL[k], marker=MARKERS[k], markersize=5, linewidth=1.8, label=labels[k])
    ax.set_xticks(x, bands)
    ax.set_ylabel("Réflectance moyenne")
    ax.set_title("Signatures spectrales moyennes par classe")
    ax.legend(ncol=2, fontsize=7.5, loc="upper left")
    ax = axes[1]
    # dispersion intra-classe des cinq classes de végétation, souvent confondues
    for k in [0, 1, 2, 3, 5]:
        ax.plot(x, mean.iloc[k], color=CATEGORICAL[k], marker=MARKERS[k], markersize=4, linewidth=1.6, label=labels[k])
        ax.fill_between(x, mean.iloc[k] - std.iloc[k], mean.iloc[k] + std.iloc[k], color=CATEGORICAL[k], alpha=0.10)
    ax.set_xticks(x, bands)
    ax.set_title("Classes végétales : moyenne ± 1 écart-type")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    return fig


def class_map(df, names, groups=None):
    labels = fr(names)
    fig, axes = plt.subplots(1, 2 if groups is not None else 1, figsize=(13 if groups is not None else 7, 5.8))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    for k in np.argsort(-df["Classes1"].value_counts().sort_index().to_numpy()):
        m = df["Classes1"] == k + 1
        ax.scatter(df.loc[m, "x"] / 1000, df.loc[m, "y"] / 1000, s=14, c=CATEGORICAL[k], marker=MARKERS[k],
                   edgecolors=SURFACE, linewidths=0.4, label=labels[k])
    handles, lab = ax.get_legend_handles_labels()
    order = np.argsort([labels.index(l) for l in lab])
    ax.legend([handles[i] for i in order], [lab[i] for i in order], fontsize=7.5, loc="upper left",
              bbox_to_anchor=(1.0, 1.0), markerscale=1.3)
    ax.set_aspect("equal")
    ax.set_xlabel("X UTM 30N (km)")
    ax.set_ylabel("Y UTM 30N (km)")
    ax.set_title("Localisation des observations par classe")
    if groups is not None:
        ax = axes[1]
        ax.scatter(df["x"] / 1000, df["y"] / 1000, s=12, c=groups, cmap="tab20", edgecolors=SURFACE, linewidths=0.3)
        for gidx in np.unique(groups):
            m = groups == gidx
            ax.text(df.loc[m, "x"].mean() / 1000, df.loc[m, "y"].mean() / 1000, str(gidx), fontsize=9,
                    fontweight="bold", color=INK, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec=AXIS, lw=0.5))
        ax.set_aspect("equal")
        ax.set_xlabel("X UTM 30N (km)")
        ax.set_title("Blocs spatiaux (k-means) pour la validation spatiale")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- Expériences

def experiment_bars(summary, title, extra=None, metric="val_f1_macro"):
    """Macro-F1 de validation (moyenne ± écart-type sur 5 graines) ; losange = test (moyenne)."""
    s = summary.iloc[::-1]
    y = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(s) + 1.4))
    ax.barh(y, s[f"{metric}_mean"], xerr=s[f"{metric}_std"], color=BLUE, height=0.6,
            error_kw=dict(ecolor=INK2, elinewidth=1, capsize=3), label="Validation (moyenne ± é.-t.)")
    ax.scatter(s["test_f1_macro_mean"], y, marker="D", s=30, color=ORANGE, zorder=3, edgecolors=SURFACE,
               label="Test (moyenne)")
    labels = s.index if extra is None else [f"{i}  [{extra(r)}]" for i, r in s.iterrows()]
    ax.set_yticks(y, labels)
    for yi, v, e in zip(y, s[f"{metric}_mean"], s[f"{metric}_std"]):
        ax.text(v + e + 0.008, yi, f"{v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("Macro-F1")
    lo = max(0, min(s[f"{metric}_mean"].min(), s["test_f1_macro_mean"].min()) - 0.08)
    ax.set_xlim(lo, max((s[f"{metric}_mean"] + s[f"{metric}_std"]).max(), s["test_f1_macro_mean"].max()) + 0.06)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def learning_curves(histories: dict, metric_pair=("train_loss", "val_loss"), ylabel="Perte", ncols=4, title=None):
    names = list(histories)
    nrows = int(np.ceil(len(names) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows), sharey=True, squeeze=False)
    for ax, n in zip(axes.flat, names):
        h = histories[n]
        ax.plot(np.arange(1, len(h[metric_pair[0]]) + 1), h[metric_pair[0]], color=BLUE, linewidth=1.5, label="Entraînement")
        ax.plot(np.arange(1, len(h[metric_pair[1]]) + 1), h[metric_pair[1]], color=ORANGE, linewidth=1.5, label="Validation")
        best = int(np.argmin(h["val_loss"])) + 1
        ax.axvline(best, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(n, fontsize=8.5)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1, :]:
        ax.set_xlabel("Époque")
    axes.flat[0].legend(fontsize=7.5)
    fig.suptitle(title or "Courbes d'apprentissage (graine 0) ; pointillé = époque de perte de validation minimale",
                 x=0.01, ha="left", fontweight="semibold", color=INK, fontsize=10.5)
    fig.tight_layout()
    return fig


def val_curves_overlay(histories: dict, keys, key="val_loss", ylabel="Perte de validation", title=""):
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for i, n in enumerate(keys):
        h = histories[n][key]
        ax.plot(np.arange(1, len(h) + 1), h, color=CATEGORICAL[i % 8], linewidth=1.6, label=n)
    ax.set_xlabel("Époque")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout()
    return fig


def train_val_gap(summary, title):
    s = summary
    y = np.arange(len(s))[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(s) + 1.3))
    h = 0.36
    ax.barh(y + h / 2, s["train_f1_macro_mean"], height=h, color=BLUE, label="Entraînement")
    ax.barh(y - h / 2, s["val_f1_macro_mean"], height=h, color=ORANGE, label="Validation")
    for yi, g in zip(y, s["gap_f1_mean"]):
        ax.text(max(s["train_f1_macro_mean"].max(), 0) + 0.02, yi, f"écart {g:+.3f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, s.index)
    ax.set_xlim(0, s["train_f1_macro_mean"].max() + 0.18)
    ax.set_xlabel("Macro-F1 (moyenne sur 5 graines)")
    ax.grid(axis="y", visible=False)
    ax.set_title(title, pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=8)
    fig.tight_layout()
    return fig


def heatmap(table: pd.DataFrame, title, fmt="{:.2f}", vmin=0, vmax=1, cmap=SEQ_BLUE, cbar_label="", figsize=None):
    fig, ax = plt.subplots(figsize=figsize or (1.0 * table.shape[1] + 3, 0.45 * table.shape[0] + 1.8))
    im = ax.imshow(table.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=35, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.grid(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                        color="white" if (v - vmin) / (vmax - vmin + 1e-12) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.8, label=cbar_label)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def confusion(cm_norm: np.ndarray, names, counts=None, title="Matrice de confusion normalisée (par ligne)"):
    labels = fr(names)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(cm_norm, cmap=SEQ_BLUE, vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels if counts is None else [f"{l} (n={c})" for l, c in zip(labels, counts)])
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = cm_norm[i, j]
            if v > 0:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Proportion de la classe réelle")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def model_comparison(table: pd.DataFrame, metrics, title):
    """table : index = modèles, colonnes = métriques."""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    n = len(table)
    w = 0.8 / n
    x = np.arange(len(metrics))
    for i, (name, row) in enumerate(table.iterrows()):
        bars = ax.bar(x + (i - (n - 1) / 2) * w, row[metrics], width=w * 0.92, color=CATEGORICAL[i], label=name)
        for b, v in zip(bars, row[metrics]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, pad=24)
    ax.legend(ncol=n, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=8)
    fig.tight_layout()
    return fig


def cv_boxplots(res: pd.DataFrame, metric="f1_macro", ylabel="Macro-F1", title=""):
    schemes = list(dict.fromkeys(res["schema"]))
    models = list(dict.fromkeys(res["modele"]))
    fig, axes = plt.subplots(1, len(schemes), figsize=(6 * len(schemes), 4.3), sharey=True)
    for ax, sch in zip(np.atleast_1d(axes), schemes):
        g = res[res["schema"] == sch]
        data = [g.loc[g["modele"] == m, metric] for m in models]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False, medianprops=dict(color=INK, linewidth=1.3))
        for patch, col in zip(bp["boxes"], CATEGORICAL):
            patch.set(facecolor=col, alpha=0.85, edgecolor=SURFACE)
        for i, d in enumerate(data):
            ax.scatter(np.full(len(d), i + 1) + np.linspace(-0.12, 0.12, len(d)), d, s=10, color=INK2, zorder=3)
        ax.set_xticks(range(1, len(models) + 1), [f"{m}\nmoy. {d.mean():.3f}" for m, d in zip(models, data)])
        ax.set_title(sch, fontsize=10)
        ax.grid(axis="x", visible=False)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontweight="semibold", color=INK)
    fig.tight_layout()
    return fig


def importance_bars(imp: pd.DataFrame, col_mean, col_std=None, title="", xlabel=""):
    s = imp.sort_values(col_mean)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(s) + 1.2))
    ax.barh(np.arange(len(s)), s[col_mean], xerr=None if col_std is None else s[col_std], color=BLUE, height=0.65,
            error_kw=dict(ecolor=INK2, elinewidth=0.9, capsize=2))
    ax.set_yticks(np.arange(len(s)), s.index)
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def confidence_hist(conf_ok, conf_err):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 1, 26)
    ax.hist(conf_ok, bins=bins, color=BLUE, alpha=0.85, label=f"Prédictions correctes (n={len(conf_ok)})", edgecolor=SURFACE)
    ax.hist(conf_err, bins=bins, color=ORANGE, alpha=0.85, label=f"Erreurs (n={len(conf_err)})", edgecolor=SURFACE)
    ax.set_xlabel("Probabilité de la classe prédite (confiance)")
    ax.set_ylabel("Nombre d'observations")
    ax.set_title("Confiance du modèle final : prédictions correctes et erreurs")
    ax.legend()
    fig.tight_layout()
    return fig


def error_map(df, idx, correct, title="Répartition spatiale des erreurs (ensemble de test et de validation)"):
    fig, ax = plt.subplots(figsize=(7, 5.8))
    ax.scatter(df["x"] / 1000, df["y"] / 1000, s=6, color=GRID, label="Autres observations")
    d = df.iloc[idx]
    ax.scatter(d.loc[correct, "x"] / 1000, d.loc[correct, "y"] / 1000, s=16, color=BLUE, marker="o",
               edgecolors=SURFACE, linewidths=0.4, label="Bien classées")
    ax.scatter(d.loc[~correct, "x"] / 1000, d.loc[~correct, "y"] / 1000, s=22, color=ORANGE, marker="X",
               edgecolors=SURFACE, linewidths=0.4, label="Mal classées")
    ax.set_aspect("equal")
    ax.set_xlabel("X UTM 30N (km)")
    ax.set_ylabel("Y UTM 30N (km)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(title)
    fig.tight_layout()
    return fig
