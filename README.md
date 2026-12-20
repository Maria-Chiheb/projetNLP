# Classification thématique de livres arabes (Fondation Hindawi)

Mini-projet NLP, Master 2 HPC, USTHB, 2026/2027. Données : https://www.safahat.org
Article de référence : T. Sabri, O. El Beggar, M. Kissi, *Comparative study of Arabic text classification using
feature vectorization methods*, Procedia Computer Science 198 (2022) 269-275.

On compare 4 représentations de textes (comptage de mots, TF-IDF, Word2Vec et une représentation proposée par le
groupe pour réduire l'impact des mots hors vocabulaire) avec 5 classifieurs (SVM, arbre de décision, forêt
aléatoire, KNN, régression logistique) pour classer des livres arabes par thème.

## Qui a fait quoi
| Étudiant | Thèmes collectés | Représentation | Dossier |
|---|---|---|---|
| 1 | `detective.fiction`, `philosophy` | Comptage de mots (BoW) | `etudiant1_bow/` |
| 2 | `histoire`, `roman` | TF-IDF | `etudiant2_tfidf/` |
| 3 | `science_fiction`, `psychologie` | Word2Vec | `etudiant3_word2vec/` |
| 4 | `economie`, `sciences_langage` (sciences du langage) | Représentation anti-OOV (n-grammes de lettres) | `etudiant4_ngrammes/` |
| Tous | | Protocole commun, harmonisation du corpus, comparaison finale, rapport | `classifieurs_communs.py`, `comparaison_finale.ipynb`, `resultats/`, `rapport/` |

## Structure du dépôt
```
README.md
requirements.txt
classifieurs_communs.py   code commun aux 4 : découpage, 5 classifieurs, métriques (écrits à la main)
comparaison_finale.ipynb   refait passer les 4 représentations par le même protocole sur les 233 livres
corpus/                   les thèmes dans un seul dossier : corpus/<theme>/<livre>.txt + fichiers de métadonnées
etudiant1_bow/            scripts src/ (collecte, vérification, prétraitement, BoW, évaluation)
etudiant2_tfidf/          notebook projet_tfidf.ipynb + scraper_safahat.py
etudiant3_word2vec/       notebook Etudiant3_word2vec.ipynb (collecte incluse)
etudiant4_ngrammes/       collecte_etudiant4.ipynb (collecte) + etudiant4_repli_oov.ipynb (représentation)
resultats/                CSV et graphiques de chaque représentation
interface/                application de consultation du corpus et des résultats  /  interface : index.html (à ouvrir dans le navigateur) + generer_donnees.py
rapport/                  rapport PDF
```

## Protocole commun
- Un livre entier = un document. Pages annexes ignorées (on garde le corps du livre).
- Découpage 2/3 entraînement, 1/3 test, par livre et par thème, fait à la main, graine 42 (`decouper_train_test`).
- Vocabulaire (BoW, TF-IDF) appris sur l'entraînement seulement : les 5 000 mots les plus fréquents.
- Normalisation L2 de chaque livre avant les classifieurs (`normaliser_l2`).
- 5 classifieurs et métriques (accuracy, précision, rappel, F1 macro) codés à la main, mêmes paramètres pour tous.
  Aucun scikit-learn ni pandas dans le code des représentations et de l'évaluation.

## Installation
    pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords')"
    «Interface » :
                  python interface/generer_donnees.py
                  puis ouvrir interface/index.html dans le navigateur

## Relancer le travail de chaque étudiant
- **Étudiant 1** (depuis `etudiant1_bow/`) :
  `python src/scrape_hindawi.py --themes detective.fiction philosophy --n 30`, puis `python src/check_corpus.py`,
  `python src/preprocess.py`, `python src/evaluate_bow.py`.
  Il faut lancer `preprocess.py` **avant** `evaluate_bow.py` : il régénère `processed/corpus.json`
  (fichier non versionné), que l'évaluation lit.
  Les scripts de prétraitement et d'évaluation lisent **tous les thèmes présents dans `corpus/`**.
- **Étudiants 2, 3 et 4** : ouvrir le notebook de son dossier avec Jupyter **depuis ce dossier**
  (les notebooks utilisent `../corpus`, `../resultats` et `../classifieurs_communs.py`) et exécuter les cellules dans l'ordre.
  La collecte se désactive avec le paramètre indiqué en tête du notebook 
- **Comparaison finale** (depuis la **racine du dépôt**) : ouvrir `comparaison_finale.ipynb` avec Jupyter
  et exécuter les cellules dans l'ordre. Il refait passer les 4 représentations par le même protocole sur
  les 233 livres (environ 25 minutes) et écrit `resultats/results_comparaison_finale.csv`,
  `oov_comparaison_finale.csv` et les graphiques de comparaison.

## Résultats
Les fichiers de chaque représentation sont dans `resultats/` (`results_bow.csv`, `results_tfidf.csv`,
`results_word2vec.csv`, `results_ngrammes.csv`), au même format : `representation,modele,accuracy,precision,recall,f1`.
Le tableau final 4 × 5 est dans `results_comparaison_finale.csv` ; les taux de mots hors vocabulaire sont dans
`oov_comparaison_finale.csv`. Les résultats d'une première évaluation sur 2 thèmes par étudiant sont conservés
dans `resultats/deux_themes/`.