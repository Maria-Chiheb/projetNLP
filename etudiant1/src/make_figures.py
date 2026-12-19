"""
Genere les tableaux et figures du rapport a partir de results/ et data/.
Usage (depuis la racine du projet) :  python src/make_figures.py
Produit dans results/figures/ :
  corpus_stats.csv        nb de livres, mots et tokens par theme
  bow_comparison.png      accuracy et F1 des 5 classifieurs (moyenne +- ecart-type sur les plis)
  bow_confusion.png       matrice de confusion du meilleur classifieur
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def corpus_stats():
    corpus = json.loads((ROOT / "data" / "processed" / "corpus.json").read_text(encoding="utf-8"))
    df = pd.DataFrame([{"theme": d["theme"], "n_tokens": len(d["text"].split())} for d in corpus])
    stats = df.groupby("theme")["n_tokens"].agg(
        livres="count", tokens_total="sum", tokens_moyen="mean", tokens_min="min", tokens_max="max").round(0)
    stats.to_csv(OUT / "corpus_stats.csv")
    print(stats, "\n")


def comparison():
    df = pd.read_csv(RESULTS / "bow_folds.csv")
    g = df.groupby("classifier")[["accuracy", "f1"]].agg(["mean", "std"])
    order = g[("f1", "mean")].sort_values(ascending=False).index
    g = g.loc[order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - 0.2, g[("accuracy", "mean")], 0.4, yerr=g[("accuracy", "std")], capsize=3, label="Accuracy")
    ax.bar(x + 0.2, g[("f1", "mean")], 0.4, yerr=g[("f1", "std")], capsize=3, label="F1 macro")
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (moyenne sur 5 plis)")
    ax.set_title("BoW : comparaison des classifieurs")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "bow_comparison.png", dpi=200)
    plt.close(fig)
    return order[0]


def confusion(best):
    data = json.loads((RESULTS / "bow_confusion.json").read_text(encoding="utf-8"))
    labels, cm = data["labels"], np.array(data["matrices"][best])
    fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(labels)), max(4, 0.9 * len(labels))))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Theme predit")
    ax.set_ylabel("Theme reel")
    ax.set_title(f"BoW + {best} : matrice de confusion (somme des 5 plis)")
    fig.tight_layout()
    fig.savefig(OUT / "bow_confusion.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    corpus_stats()
    best = comparison()
    confusion(best)
    print(f"Meilleur classifieur (F1) : {best}\nFigures dans {OUT}")
