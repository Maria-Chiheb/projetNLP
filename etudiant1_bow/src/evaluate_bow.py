"""
Evaluation de la representation BoW avec les 5 classifieurs de l'article.

Meme protocole que les etudiants 2 et 3, avec le MEME code (classifieurs_communs.py) :
  - documents = livres ENTIERS (corps du livre, pages annexes ignorees)
  - decoupage 2/3 entrainement - 1/3 test, par livre, a la main (decouper_train_test, graine 42)
  - vocabulaire appris sur l'entrainement uniquement : les 5000 mots les plus frequents
    (meme regle que le TF-IDF de l'etudiant 2), mots d'une seule lettre ignores
  - etape commune : normalisation L2 de chaque livre (normaliser_l2) avant les classifieurs
  - 5 classifieurs et metriques (moyenne macro) codes a la main : classifieurs_communs.py
  - aucun scikit-learn, aucun pandas

Usage (depuis la racine du projet) :  python src/evaluate_bow.py
Entree  : data/processed/corpus.json   (produit par preprocess.py)
Sorties : data/split_train_test.csv, resultats/results_bow.csv, resultats/bow_confusion.json,
          resultats/bow_details.json, resultats/bow_comparison.png, bow_confusion.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # classifieurs_communs.py est a la racine du depot
from bow import bow_vectoriser_corpus, build_vocabulary, oov_rate, unseen_rate    # TP7
from classifieurs_communs import (calculer_metriques, decouper_train_test,
                                  matrice_confusion, normaliser_l2, predire_5_classifieurs)

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(RACINE, "processed", "corpus.json")
SPLIT = os.path.join(RACINE, "split_train_test.csv")
RESULTATS = os.path.join(os.path.dirname(RACINE), "resultats")      # resultats/ a la racine du depot
FIGURES = RESULTATS

NB_MAX_MOTS = 5000    # meme taille de vocabulaire que le TF-IDF de l'etudiant 2


def charger_corpus():
    """Livres tries par theme puis par identifiant : l'ordre doit etre FIXE, car le
    decoupage travaille avec les positions des livres."""
    f = open(CORPUS, encoding="utf-8")
    corpus = json.load(f)
    f.close()
    corpus.sort(key=lambda livre: (livre["theme"], livre["id"]))
    return corpus


def main():
    os.makedirs(FIGURES, exist_ok=True)

    # 1) charger le corpus (un livre = un document)
    corpus = charger_corpus()
    themes = [livre["theme"] for livre in corpus]
    liste_themes = sorted(set(themes))
    print(len(corpus), "livres,", len(liste_themes), "themes :", liste_themes)

    # 2) decoupage 2/3 - 1/3 par livre, a la main (code commun)
    train, test = decouper_train_test(themes)
    print("train :", len(train), "livres | test :", len(test), "livres")

    # fichier partage avec le groupe (ecrit a la main, sans module csv)
    f = open(SPLIT, "w", encoding="utf-8")
    f.write("id,theme,ensemble\n")
    for i in range(len(corpus)):
        ensemble = "train" if i in train else "test"
        f.write(corpus[i]["id"] + "," + corpus[i]["theme"] + "," + ensemble + "\n")
    f.close()

    # 3) BoW a la main (TP7) : vocabulaire appris sur l'entrainement seulement
    docs_train = [corpus[i]["text"].split() for i in train]
    docs_test = [corpus[i]["text"].split() for i in test]
    y_train = [themes[i] for i in train]
    y_test = [themes[i] for i in test]

    vocabulaire = build_vocabulary(docs_train, min_df=1, max_features=NB_MAX_MOTS)   # TP7, partie 1
    X_train = bow_vectoriser_corpus(docs_train, vocabulaire)                          # TP7, partie 2
    X_test = bow_vectoriser_corpus(docs_test, vocabulaire)
    taux_oov = oov_rate(docs_test, vocabulaire)
    taux_inconnus = unseen_rate(docs_test, docs_train)
    print("vocabulaire =", len(vocabulaire), "mots | hors vocabulaire (test) =",
          round(100 * taux_oov, 2), "% | jamais vus a l'entrainement =", round(100 * taux_inconnus, 2), "%")

    # 4) etape COMMUNE aux 4 representations : normalisation L2 de chaque livre
    X_train = normaliser_l2(X_train)
    X_test = normaliser_l2(X_test)

    # 5) les 5 classifieurs (codes a la main, code commun) et les metriques
    classes = sorted(set(y_train))
    predictions = predire_5_classifieurs(X_train, y_train, X_test)

    resultats = []
    print("\n" + "modele".ljust(24), "accuracy", "precision", "recall", "f1")
    for nom in predictions:
        m = calculer_metriques(y_test, predictions[nom], classes)
        resultats.append({"representation": "BoW", "modele": nom, "accuracy": round(m["accuracy"], 4),
                          "precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
                          "f1": round(m["f1"], 4)})
        print(nom.ljust(24), round(m["accuracy"], 3), "   ", round(m["precision"], 3), "     ",
              round(m["recall"], 3), "  ", round(m["f1"], 3))

    # 6) fichiers de resultats (meme format que results_tfidf.csv et results_word2vec.csv)
    f = open(os.path.join(RESULTATS, "results_bow.csv"), "w", encoding="utf-8")
    f.write("representation,modele,accuracy,precision,recall,f1\n")
    for r in resultats:
        f.write(r["representation"] + "," + r["modele"] + "," + str(r["accuracy"]) + ","
                + str(r["precision"]) + "," + str(r["recall"]) + "," + str(r["f1"]) + "\n")
    f.close()

    matrices = {}
    for nom in predictions:
        matrices[nom] = matrice_confusion(y_test, predictions[nom], classes)
    f = open(os.path.join(RESULTATS, "bow_confusion.json"), "w", encoding="utf-8")
    json.dump({"labels": classes, "matrices": matrices}, f, ensure_ascii=False, indent=2)
    f.close()

    f = open(os.path.join(RESULTATS, "bow_details.json"), "w", encoding="utf-8")
    json.dump({"vocab_size": len(vocabulaire), "max_features": NB_MAX_MOTS, "oov_rate": taux_oov,
               "unseen_rate": taux_inconnus, "n_train": len(train), "n_test": len(test)},
              f, indent=2)
    f.close()

    # 7) graphiques pour le rapport
    noms = [r["modele"] for r in resultats]
    acc = [r["accuracy"] for r in resultats]
    f1s = [r["f1"] for r in resultats]
    positions = np.arange(len(noms))
    plt.figure(figsize=(9, 4))
    plt.bar(positions - 0.2, acc, 0.4, label="accuracy")
    plt.bar(positions + 0.2, f1s, 0.4, label="F1 macro")
    plt.xticks(positions, noms, rotation=20)
    plt.ylim(0, 1.05)
    plt.title("BoW : comparaison des 5 classifieurs (livres entiers)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "bow_comparison.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
    for ax, nom in zip(axes, predictions):
        matrice = matrices[nom]
        ax.imshow(matrice, cmap="Blues")
        for a in range(len(classes)):
            for b in range(len(classes)):
                ax.text(b, a, matrice[a][b], ha="center", va="center")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes)
        ax.set_title(nom)
        ax.set_xlabel("Predit")
        ax.set_ylabel("Reel")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES, "bow_confusion.png"), dpi=150)
    plt.close()
    print("\nresults_bow.csv et figures enregistres dans", RESULTATS)


if __name__ == "__main__":
    main()
