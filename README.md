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
| 1. Collecte | `python src/scrape_hindawi.py --themes detective.fiction philosophy --n 30` | `data/raw/<theme>/*.txt` + `metadata.json` |
| 2. Vérification | `python src/check_corpus.py` | ≥ 25 livres par thème, aucun livre dans deux thèmes |
| 3. Prétraitement | `python src/preprocess.py` | `data/processed/corpus.json` |
| 4. Évaluation BoW | `python src/evaluate_bow.py --stabilite` | `data/split_train_test.csv`, `results/results_bow*.csv` |
| 4 bis (variante TP7) | `python src/evaluate_bow.py --max-features 0 --stabilite` | idem avec vocabulaire complet (`*_vocab_complet*`) |
| 5. Figures | `python src/make_figures.py` | `results/figures/` |

Si la collecte s'interrompt, relancer la même commande : elle reprend où elle s'est arrêtée.

## 3. Protocole commun aux 4 représentations
| # | Règle | Où dans le code |
|---|---|---|
| 1 | Découpage **2/3 entraînement – 1/3 test, par livre**, stratifié par thème, graine **42** | `evaluate_bow.py` → `data/split_train_test.csv` (fichier partagé) |
| 2 | Prétraitement : lettres arabes seulement, stopwords arabes NLTK, sans diacritiques ni tatweel, alif normalisé (آ أ إ → ا), **sans stemming**, aucune autre transformation | `preprocess.py` |
| 3 | Livres **entiers** (1 livre = 1 document) | `preprocess.py`, `evaluate_bow.py` |
| 4 | Pages annexes `/0.x/` ignorées : on garde le corps du livre | `scrape_hindawi.py` (`ANNEX_REGEX`) |
| 5 | Métriques : accuracy, précision / rappel / **F1 en moyenne macro** ; mêmes 5 modèles, mêmes noms | `evaluate_bow.py` |

Le vocabulaire BoW est appris **sur l'entraînement uniquement** (pas de fuite de données) :
les 5 000 mots les plus fréquents (comme `TfidfVectorizer(max_features=5000)` de l'étudiant 2),
les mots d'une seule lettre étant ignorés (comme `TfidfVectorizer`).

## 4. Fichiers
    src/scrape_hindawi.py   collecte (requests + BeautifulSoup + re, TP1)
    src/check_corpus.py     vérification du corpus (≥ 25 livres/thème, pas de doublon)
    src/preprocess.py       prétraitement COMMUN à toute l'équipe (re TP1, RegexpTokenizer + stopwords TP2)
    src/bow.py              BoW codé à la main : build_vocabulary, bow_vectoriser, bow_vectoriser_corpus (TP7)
    src/evaluate_bow.py     5 classifieurs, découpage commun, métriques macro, étude de stabilité
    src/make_figures.py     tableaux et graphiques du rapport
    data/raw/               corpus brut, un dossier par thème
    data/processed/         corpus prétraité (corpus.json)
    data/split_train_test.csv   découpage train/test PARTAGÉ (id, theme, ensemble)
    results/                résultats (results_bow.csv = même format que results_tfidf.csv)

## 5. Fusion du corpus de l'équipe (évaluation finale)
- 8 thèmes **distincts** au total, ≥ 25 livres chacun, tous dans un seul `data/raw/<theme>/`.
- Un seul `preprocess.py` (celui-ci) et un seul `data/split_train_test.csv`, **généré une seule fois
  sur le corpus complet** puis partagé : l'ordre des livres change le découpage, deux corpus
  différents donnent donc deux découpages différents avec la même graine.
- Lancer `python src/check_corpus.py` avant toute évaluation ; si le corpus change, supprimer
  `data/split_train_test.csv` pour le régénérer.

## 6. Outils hors TP (imposés par l'énoncé du projet)
`scikit-learn` (5 classifieurs, découpage train/test, métriques) et `pandas` (tableaux de résultats).
Tout le reste (collecte, nettoyage, tokenisation, stopwords, BoW) utilise uniquement les outils des TP.

## 7. Sources
- Données : Fondation Hindawi, https://www.safahat.org
- Article de référence : T. Sabri, O. El Beggar, M. Kissi, Procedia Computer Science 198 (2022) 269-275.
