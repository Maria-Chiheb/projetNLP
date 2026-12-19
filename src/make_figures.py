"""
Tableaux et figures du rapport, a partir de data/processed/corpus.json et de results/.
Usage (depuis la racine du projet) :
  python src/make_figures.py                      # resultats BoW avec vocabulaire de 5000 mots
  python src/make_figures.py --vocab-complet      # resultats BoW avec vocabulaire complet (TP7)

Produit dans results/figures/ :
  corpus_stats.csv                  livres, tokens, vocabulaire et hapax par theme (description du corpus)
  bow_comparison[_tag].png          accuracy et F1 macro des 5 classifieurs (graine commune)
  bow_confusion[_tag].png           matrice de confusion du meilleur classifieur (ensemble de test)
  bow_stabilite[_tag].png           accuracy moyenne +- ecart-type sur 10 graines (si --stabilite a ete lance)
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "figures"


def corpus_stats():
    corpus = json.loads((ROOT / "data" / "processed" / "corpus.json").read_text(encoding="utf-8"))
    rows = []
    for theme in sorted({d["theme"] for d in corpus}):
        docs = [d["text"].split() for d in corpus if d["theme"] == theme]
        freq = Counter(w for d in docs for w in d)                      # FreqDist (TP3)
        sizes = [len(d) for d in docs]
        rows.append({"theme": theme, "livres": len(docs), "tokens_total": sum(sizes),
                     "tokens_moyen": round(float(np.mean(sizes))), "tokens_min": min(sizes),
                     "tokens_max": max(sizes), "vocabulaire": len(freq),
                     "hapax": sum(1 for c in freq.values() if c == 1)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "corpus_stats.csv", index=False)
    print(df.to_string(index=False), "\n")


def comparison(tag):
    df = pd.read_csv(RESULTS / f"results_bow{tag}.csv").sort_values("f1", ascending=False)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, df["accuracy"], 0.4, label="Accuracy")
    ax.bar(x + 0.2, df["f1"], 0.4, label="F1 macro")
    for i, (a, f) in enumerate(zip(df["accuracy"], df["f1"])):
        ax.text(i - 0.2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, f + 0.01, f"{f:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["modele"], rotation=15)
    ax.set_ylim(0, 1.12)
    ax.set_title("BoW : comparaison des 5 classifieurs (livres entiers, graine 42)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / f"bow_comparison{tag}.png", dpi=200)
    plt.close(fig)
    return df.iloc[0]["modele"]


def confusion(best, tag):
    data = json.loads((RESULTS / f"bow_confusion{tag}.json").read_text(encoding="utf-8"))
    labels, cm = data["labels"], np.array(data["matrices"][best])
    size = max(4, 0.9 * len(labels))
    fig, ax = plt.subplots(figsize=(size, size))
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
    ax.set_title(f"BoW + {best} : matrice de confusion (test)")
    fig.tight_layout()
    fig.savefig(OUT / f"bow_confusion{tag}.png", dpi=200)
    plt.close(fig)


def stability(tag):
    path = RESULTS / f"results_bow_10_graines{tag}.csv"
    if not path.exists():
        return
    df = pd.read_csv(path, header=[0, 1], index_col=0)
    acc = df["accuracy"].sort_values("mean", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(acc)), acc["mean"], yerr=acc["std"], capsize=4, color="#4C72B0")
    ax.set_xticks(range(len(acc)))
    ax.set_xticklabels(acc.index, rotation=15)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy (moyenne +- ecart-type)")
    ax.set_title("BoW : stabilite sur 10 graines de decoupage (42 a 51)")
    fig.tight_layout()
    fig.savefig(OUT / f"bow_stabilite{tag}.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-complet", action="store_true", help="figures du BoW a vocabulaire complet")
    a = ap.parse_args()
    tag = "_vocab_complet" if a.vocab_complet else ""
    OUT.mkdir(parents=True, exist_ok=True)
    corpus_stats()
    best = comparison(tag)
    confusion(best, tag)
    stability(tag)
    print(f"Meilleur classifieur (F1) : {best}\nFigures dans {OUT}")
