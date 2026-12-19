"""
Complements BoW (HORS protocole commun) : memes fonctions que evaluate_bow.py (code de l'equipe).

  1. controle SANS normalisation L2 (comptes bruts), meme decoupage (graine 42) ;
  2. stabilite : decoupage 2/3 - 1/3 refait avec les graines 42 a 51 (seule la graine change).

Usage (depuis la racine du projet) :  python src/complements_bow.py
Sortie  : resultats/complements_bow.txt
"""
import os
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # classifieurs_communs.py est a la racine du depot
from bow import bow_vectoriser_corpus, build_vocabulary
from classifieurs_communs import (calculer_metriques, decouper_train_test,
                                  normaliser_l2, predire_5_classifieurs)
from evaluate_bow import NB_MAX_MOTS, RESULTATS, charger_corpus


def evaluer(corpus, themes, graine, avec_l2):
    """Accuracy des 5 classifieurs pour un decoupage (graine) avec ou sans normalisation L2."""
    train, test = decouper_train_test(themes, graine)
    docs_train = [corpus[i]["text"].split() for i in train]
    docs_test = [corpus[i]["text"].split() for i in test]
    y_train = [themes[i] for i in train]
    y_test = [themes[i] for i in test]
    vocabulaire = build_vocabulary(docs_train, min_df=1, max_features=NB_MAX_MOTS)
    X_train = bow_vectoriser_corpus(docs_train, vocabulaire)
    X_test = bow_vectoriser_corpus(docs_test, vocabulaire)
    if avec_l2:
        X_train = normaliser_l2(X_train)
        X_test = normaliser_l2(X_test)
    classes = sorted(set(y_train))
    predictions = predire_5_classifieurs(X_train, y_train, X_test)
    return {nom: calculer_metriques(y_test, predictions[nom], classes)["accuracy"] for nom in predictions}


def main():
    corpus = charger_corpus()
    themes = [livre["theme"] for livre in corpus]
    lignes = []

    avec = evaluer(corpus, themes, 42, True)
    sans = evaluer(corpus, themes, 42, False)
    lignes.append("1) Normalisation L2 : accuracy, graine 42")
    lignes.append("modele".ljust(24) + "avec L2   sans L2")
    for nom in avec:
        lignes.append(nom.ljust(24) + str(round(avec[nom], 2)).ljust(10) + str(round(sans[nom], 2)))

    lignes.append("")
    lignes.append("2) Stabilite : accuracy sur 10 graines de decoupage (42 a 51), avec L2")
    resultats = [evaluer(corpus, themes, graine, True) for graine in range(42, 52)]
    lignes.append("modele".ljust(24) + "moyenne  ecart-type  min   max")
    for nom in resultats[0]:
        v = np.array([r[nom] for r in resultats])
        lignes.append(nom.ljust(24) + str(round(v.mean(), 3)).ljust(9) + str(round(v.std(ddof=1), 3)).ljust(11)
                      + str(round(v.min(), 2)).ljust(6) + str(round(v.max(), 2)))

    texte = "\n".join(lignes)
    print(texte)
    f = open(os.path.join(RESULTATS, "complements_bow.txt"), "w", encoding="utf-8")
    f.write(texte + "\n")
    f.close()


if __name__ == "__main__":
    main()
