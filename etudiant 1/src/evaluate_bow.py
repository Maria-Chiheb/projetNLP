"""
Evaluation de la representation BoW avec les 5 classifieurs de l'article.
Meme protocole et memes formats de fichiers que le notebook TF-IDF de l'etudiant 2.

PROTOCOLE COMMUN :
  - documents = livres ENTIERS (corps du livre, pages annexes /0.x/ ignorees)
  - un seul decoupage 2/3 entrainement - 1/3 test, par livre, stratifie par theme, graine 42,
    enregistre dans data/split_train_test.csv (id, theme, ensemble) : FICHIER PARTAGE par le groupe
  - vocabulaire appris sur l'entrainement uniquement
  - metriques : accuracy, precision / rappel / F1 en moyenne MACRO

Usage (depuis la racine du projet) :
  python src/evaluate_bow.py                    # BoW, vocabulaire = 5000 mots les plus frequents (comme le TF-IDF)
  python src/evaluate_bow.py --max-features 0   # BoW, vocabulaire complet (TP7)
  python src/evaluate_bow.py --stabilite        # + etude de stabilite sur 10 graines (42 a 51)
"""
import argparse
import json
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from bow import bow_vectoriser_corpus, build_vocabulary, oov_rate, unseen_rate

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "processed" / "corpus.json"
SPLIT = ROOT / "data" / "split_train_test.csv"
RESULTS = ROOT / "results"

SEED = 42            # graine commune
TEST_SIZE = 1 / 3    # 2/3 train - 1/3 test
STRATIFY = True
AVERAGE = "macro"
MAX_FEATURES = 5000  # meme taille de vocabulaire que le TF-IDF de l'etudiant 2


def make_models():
    """Memes modeles et memes noms que le notebook TF-IDF (pour concatener les resultats)."""
    return {
        "SVM":                   LinearSVC(random_state=SEED),
        "Arbre de décision":     DecisionTreeClassifier(random_state=SEED),
        "Forêt aléatoire":       RandomForestClassifier(n_estimators=100, random_state=SEED),
        "KNN":                   KNeighborsClassifier(n_neighbors=5),
        "Régression logistique": LogisticRegression(max_iter=1000, random_state=SEED),
    }


def split_books(df, seed):
    labels = df["theme"] if STRATIFY else None
    return train_test_split(df, test_size=TEST_SIZE, random_state=seed, stratify=labels)


def load_split(df):
    """Cree une seule fois data/split_train_test.csv, puis le recharge (partage par le groupe)."""
    if not SPLIT.exists():
        train, test = split_books(df, SEED)
        pd.concat([train.assign(ensemble="train"), test.assign(ensemble="test")])[["id", "theme", "ensemble"]] \
            .sort_values("id").to_csv(SPLIT, index=False)
    sp = pd.read_csv(SPLIT, dtype={"id": str})
    assert set(sp["id"]) == set(df["id"]), \
        "split_train_test.csv ne correspond pas au corpus : supprimez-le si le corpus a change"
    ens = dict(zip(sp["id"], sp["ensemble"]))
    return df[df["id"].map(ens) == "train"], df[df["id"].map(ens) == "test"]


def vectorize(train, test, max_features):
    tr = [t.split() for t in train["doc"]]
    te = [t.split() for t in test["doc"]]
    vocab = build_vocabulary(tr, min_df=1, max_features=max_features)       # TP7, partie 1
    return (bow_vectoriser_corpus(tr, vocab), bow_vectoriser_corpus(te, vocab),   # TP7, partie 2
            vocab, oov_rate(te, vocab), unseen_rate(te, tr))


def evaluate(model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average=AVERAGE, zero_division=0)
    return pred, {"accuracy": accuracy_score(yte, pred), "precision": p, "recall": r, "f1": f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-features", type=int, default=MAX_FEATURES, help="0 = vocabulaire complet")
    ap.add_argument("--stabilite", action="store_true", help="etude sur 10 graines (42 a 51)")
    a = ap.parse_args()
    mf = a.max_features or None
    tag = "" if mf == MAX_FEATURES else "_vocab_complet" if mf is None else f"_mf{mf}"

    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    df = pd.DataFrame([{"id": d["id"], "theme": d["theme"], "doc": d["text"]} for d in corpus]).sort_values("id")
    df = df.reset_index(drop=True)
    assert df["id"].is_unique, "Un meme livre est dans deux themes : lancez check_corpus.py"
    themes = sorted(df["theme"].unique())

    train, test = load_split(df)
    print(f"{len(df)} livres, {len(themes)} themes {themes} | train {len(train)} / test {len(test)}")
    Xtr, Xte, vocab, oov, unseen = vectorize(train, test, mf)
    print(f"vocabulaire = {len(vocab)} mots | hors vocabulaire (test) = {oov:.2%} | "
          f"jamais vus a l'entrainement = {unseen:.2%}\n")

    RESULTS.mkdir(exist_ok=True)
    ytr, yte = train["theme"], test["theme"]
    results, preds, cms = [], {"id": list(test["id"]), "theme": list(yte)}, {}
    for name, model in make_models().items():
        pred, m = evaluate(model, Xtr, ytr, Xte, yte)
        results.append({"representation": "BoW", "modele": name, **m})
        preds[name] = list(pred)
        cms[name] = confusion_matrix(yte, pred, labels=themes).tolist()
    df_res = pd.DataFrame(results).round(4)
    df_res.to_csv(RESULTS / f"results_bow{tag}.csv", index=False)        # meme format que results_tfidf.csv
    pd.DataFrame(preds).to_csv(RESULTS / f"bow_predictions{tag}.csv", index=False)
    (RESULTS / f"bow_confusion{tag}.json").write_text(json.dumps(
        {"labels": themes, "matrices": cms}, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / f"bow_details{tag}.json").write_text(json.dumps(
        {"vocab_size": len(vocab), "max_features": mf, "oov_rate": oov, "unseen_rate": unseen,
         "n_train": len(train), "n_test": len(test)}, indent=2), encoding="utf-8")
    print(df_res.to_string(index=False))

    if a.stabilite:
        rows = []
        for seed in range(SEED, SEED + 10):
            tr, te = split_books(df, seed)
            Xa, Xb, *_ = vectorize(tr, te, mf)
            for name, model in make_models().items():
                _, m = evaluate(model, Xa, tr["theme"], Xb, te["theme"])
                rows.append({"seed": seed, "modele": name, **m})
        summary = pd.DataFrame(rows).groupby("modele")[["accuracy", "precision", "recall", "f1"]] \
                    .agg(["mean", "std"]).round(4)
        summary.to_csv(RESULTS / f"results_bow_10_graines{tag}.csv")
        print("\nStabilite sur 10 graines (42 a 51) :")
        print(summary)


if __name__ == "__main__":
    main()
