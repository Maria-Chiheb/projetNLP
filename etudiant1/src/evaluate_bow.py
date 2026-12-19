"""
Evaluation de la representation BoW avec les 5 classifieurs de l'article
(SVM, arbre de decision, foret aleatoire, KNN, regression logistique).

PROTOCOLE COMMUN (a appliquer identiquement aux 4 representations) :
  - validation croisee stratifiee a 5 plis, memes plis pour tous (data/splits.json)
  - le vocabulaire est construit sur les documents d'ENTRAINEMENT uniquement
    (jamais sur le test, cf. TP6) ; les mots du test absents du vocabulaire = OOV
  - metriques : accuracy, precision / rappel / F1 macro
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from bow import bow_vectoriser_corpus, build_vocabulary, oov_rate

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "processed" / "corpus.json"
SPLITS = ROOT / "data" / "splits.json"
RESULTS = ROOT / "results"

N_FOLDS = 5
SEED = 42
MIN_DF = 2      # parametre COMMUN : mot present dans >= 2 documents d'entrainement


def get_classifiers():
    return {
        "SVM": SVC(kernel="linear"),
        "DecisionTree": DecisionTreeClassifier(random_state=SEED),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "LogReg": LogisticRegression(max_iter=1000),
    }


def load_splits(ids, labels):
    """Cree (une seule fois) puis recharge les plis communs a toute l'equipe."""
    if SPLITS.exists():
        return json.loads(SPLITS.read_text(encoding="utf-8"))
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = [{"train": [ids[i] for i in tr], "test": [ids[i] for i in te]}
             for tr, te in skf.split(ids, labels)]
    SPLITS.write_text(json.dumps(folds, indent=2), encoding="utf-8")
    return folds


def main():
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    corpus.sort(key=lambda d: d["id"])
    ids = [d["id"] for d in corpus]
    assert len(ids) == len(set(ids)), "Un meme livre est present dans deux themes : lancez check_corpus.py"
    by_id = {d["id"]: d for d in corpus}
    themes = sorted({d["theme"] for d in corpus})
    print(f"{len(corpus)} documents, {len(themes)} themes : {themes}")

    folds = load_splits(ids, [d["theme"] for d in corpus])
    rows, y_true_all, preds_all = [], [], {n: [] for n in get_classifiers()}

    for k, fold in enumerate(folds, 1):
        train = [by_id[i] for i in fold["train"]]
        test = [by_id[i] for i in fold["test"]]
        tr_docs = [d["text"].split() for d in train]
        te_docs = [d["text"].split() for d in test]
        y_tr = [d["theme"] for d in train]
        y_te = [d["theme"] for d in test]

        vocab = build_vocabulary(tr_docs, min_df=MIN_DF)          # TP7 partie 1
        X_tr = bow_vectoriser_corpus(tr_docs, vocab)               # TP7 partie 2
        X_te = bow_vectoriser_corpus(te_docs, vocab)
        oov = oov_rate(te_docs, vocab)
        print(f"Pli {k}: vocabulaire={len(vocab)}  taux OOV test={oov:.2%}")
        y_true_all += y_te

        for name, clf in get_classifiers().items():
            t0 = time.time()
            clf.fit(X_tr, y_tr)
            pred = clf.predict(X_te)
            p, r, f1, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)
            rows.append({"fold": k, "classifier": name, "accuracy": accuracy_score(y_te, pred),
                         "precision": p, "recall": r, "f1": f1, "vocab_size": len(vocab),
                         "oov_rate": oov, "time_s": time.time() - t0})
            preds_all[name] += list(pred)

    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "bow_folds.csv", index=False)
    summary = (df.groupby("classifier")[["accuracy", "precision", "recall", "f1", "oov_rate"]]
                 .agg(["mean", "std"]).round(4))
    summary.to_csv(RESULTS / "bow_summary.csv")
    print("\n=== BoW : moyenne sur les plis ===")
    print(df.groupby("classifier")[["accuracy", "precision", "recall", "f1"]].mean().round(4))

    cms = {n: confusion_matrix(y_true_all, p, labels=themes).tolist() for n, p in preds_all.items()}
    (RESULTS / "bow_confusion.json").write_text(
        json.dumps({"labels": themes, "matrices": cms}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
