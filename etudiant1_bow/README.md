# Classification thématique de livres arabes (Fondation Hindawi)
Projet NLP - Master 2 HPC - USTHB.
**Étudiant 1 : collecte (2 thèmes), prétraitement commun, représentation 1 = sac de mots (BoW).**
Thèmes de l'étudiant 1 : `detective.fiction` et `philosophy` (30 livres chacun, minimum exigé : 25).

## 1. Installation (une seule fois)
    pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords')"

## 2. Pipeline : toutes les commandes se lancent DEPUIS LA RACINE du projet
| Étape | Commande | Résultat |
|---|---|---|
| 0 (facultatif) | `python src/scrape_hindawi.py --inspect https://www.safahat.org/books/16928272/1/` | vérifie la structure HTML |
| 1. Collecte | `python src/scrape_hindawi.py --themes detective.fiction philosophy --n 30` | `../corpus/<theme>/*.txt` + `metadata.json` |
| 2. Vérification | `python src/check_corpus.py` | ≥ 25 livres par thème, aucun livre dans deux thèmes |
| 3. Prétraitement | `python src/preprocess.py` | `data/processed/corpus.json` |
| 4. Évaluation BoW | `python src/evaluate_bow.py` | `data/split_train_test.csv`, `results/results_bow.csv`, `../resultats/` |

Si la collecte s'interrompt, relancer la même commande : elle reprend où elle s'est arrêtée.

## 3. Protocole commun aux 4 représentations
| # | Règle | Où dans le code |
|---|---|---|
| 1 | Découpage **2/3 entraînement – 1/3 test, par livre**, par thème, **à la main**, graine **42** | `classifieurs_communs.py` → `decouper_train_test` |
| 2 | Prétraitement : lettres arabes seulement, stopwords arabes NLTK, sans diacritiques ni tatweel, alif normalisé (آ أ إ → ا), **sans stemming** | `preprocess.py` |
| 3 | Livres **entiers** (1 livre = 1 document) | `preprocess.py`, `evaluate_bow.py` |
| 4 | Pages annexes `/0.x/` ignorées : on garde le corps du livre | `scrape_hindawi.py` (`ANNEX_REGEX`) |
| 5 | 5 classifieurs et métriques (accuracy, précision / rappel / **F1 macro**) **codés à la main**, mêmes paramètres pour tous | `classifieurs_communs.py` |
| 6 | Normalisation L2 de chaque livre avant les classifieurs (étape commune aux 4 représentations) | `classifieurs_communs.py` → `normaliser_l2` |

Le vocabulaire BoW est appris **sur l'entraînement uniquement** : les 5 000 mots les plus fréquents
(même règle que le TF-IDF de l'étudiant 2), les mots d'une seule lettre étant ignorés.
C'est un écart au TP7 (vocabulaire complet), justifié par le temps de calcul des classifieurs écrits à la main.

## 4. Fichiers
    src/scrape_hindawi.py        collecte (requests + BeautifulSoup + re, TP1)
    src/check_corpus.py          vérification du corpus (≥ 25 livres/thème, pas de doublon)
    src/preprocess.py            prétraitement COMMUN à toute l'équipe (re TP1, RegexpTokenizer + stopwords TP2)
    src/bow.py                   BoW codé à la main : build_vocabulary, bow_vectoriser, bow_vectoriser_corpus (TP7)
    src/classifieurs_communs.py  découpage, 5 classifieurs et métriques codés à la main (code commun au groupe)
    src/evaluate_bow.py          évaluation du BoW + fichiers de résultats + graphiques du rapport
    ../corpus/                    corpus brut, un dossier par thème
    data/processed/              corpus prétraité (corpus.json)
    data/split_train_test.csv    découpage train/test (id, theme, ensemble)
    results/                     results_bow.csv (même format que results_tfidf.csv et results_word2vec.csv)

## 5. Fusion du corpus de l'équipe (évaluation finale)
- 8 thèmes **distincts** au total, ≥ 25 livres chacun, tous dans un seul `../corpus/<theme>/`.
- Un seul `preprocess.py` et un seul découpage, **calculé une seule fois sur le corpus complet** (livres triés
  par thème puis par identifiant, comme dans `evaluate_bow.py`) : le découpage dépend de l'ordre des livres.
- Lancer `python src/check_corpus.py` avant toute évaluation.

## 6. Outils hors TP
`numpy` et `matplotlib` (vecteurs et graphiques). Aucun scikit-learn, aucun pandas : le découpage,
les 5 classifieurs et les métriques sont codés à la main (`classifieurs_communs.py`).

## 7. Sources
- Données : Fondation Hindawi, https://www.safahat.org
- Article de référence : T. Sabri, O. El Beggar, M. Kissi, Procedia Computer Science 198 (2022) 269-275.
