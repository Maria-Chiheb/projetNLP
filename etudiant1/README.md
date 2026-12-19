# Classification thematique de livres arabes (Fondation Hindawi)
Projet NLP - Master 2 HPC - USTHB. Partie : collecte, pretraitement, representation BoW.

## 1. Installation (une seule fois)
    pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords')"

## 2. Toutes les commandes se lancent DEPUIS LA RACINE du projet
    cd "chemin\vers\nlp_hindawi"

## 3. Pipeline, dans cet ordre
| Etape | Commande | Resultat |
|---|---|---|
| 0 (facultatif) | `python src/scrape_hindawi.py --inspect https://www.safahat.org/books/16928272/1/` | verifie la structure HTML |
| 1. Collecte | `python src/scrape_hindawi.py --themes detective.fiction philosophy --n 30` | `data/raw/<theme>/*.txt` |
| 2. Verification | `python src/check_corpus.py` | >= 25 livres par theme, pas de doublon |
| 3. Pretraitement | `python src/preprocess.py` | `data/processed/corpus.json` |
| 4. Evaluation BoW | `python src/evaluate_bow.py` | `results/bow_*.csv/json` |
| 5. Figures | `python src/make_figures.py` | `results/figures/` |

Si la collecte s'interrompt, relancer la meme commande : elle reprend ou elle s'est arretee.

## 4. Fichiers
(Stemming arabe desactive par defaut : voir USE_STEMMING dans src/preprocess.py)

    src/scrape_hindawi.py   collecte (requests + BeautifulSoup, TP1)
    src/check_corpus.py     verification du corpus
    src/preprocess.py       pretraitement arabe COMMUN a toute l'equipe (TP2, TP7)
    src/bow.py              representation BoW codee a la main (TP7)
    src/evaluate_bow.py     5 classifieurs, validation croisee a 5 plis
    src/make_figures.py     tableaux et graphiques du rapport
    data/splits.json        plis communs aux 4 representations (cree par la 1re evaluation)

## 5. Regles d'equipe
- Un theme = un seul etudiant ; 8 themes distincts au total, >= 25 livres chacun.
- Tous utilisent le MEME preprocess.py et le MEME data/splits.json.
- Ne jamais modifier le fichier d'un camarade sans le prevenir.
- Source des donnees : Fondation Hindawi, https://www.safahat.org
- Article de reference : T. Sabri, O. El Beggar, M. Kissi, Procedia Computer Science 198 (2022) 269-275.
