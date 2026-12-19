"""
Pretraitement COMMUN du groupe (protocole commun, regle 2), sur le modele de preprocess(doc) du TP7.

Ordre des operations :
  1. normalisation : suppression des diacritiques et du tatweel, alif unifie (آ أ إ -> ا)   [re, TP1]
  2. on ne garde que les lettres arabes (ponctuation, chiffres, lettres latines supprimes) [re.sub, TP1]
  3. tokenisation                                                                          [RegexpTokenizer, TP2]
  4. suppression des stopwords arabes (liste NLTK, normalisee de la meme facon)            [stopwords, TP2]

Il n'y a VOLONTAIREMENT :
  - aucun stemming (les stemmers du TP2 sont anglais, et le protocole commun l'interdit) ;
  - aucune autre transformation (ni ة -> ه, ni ى -> ي, ni suppression de mots d'une lettre :
    ce dernier filtre est fait a la vectorisation, comme le fait TfidfVectorizer chez l'etudiant 2).

Entree  : ../corpus/<theme>/<id>.txt   (un livre entier par fichier)
Sortie  : data/processed/corpus.json  (liste de {"id", "theme", "text"}, text = tokens separes par des espaces)

Usage (depuis la racine du projet) :  python src/preprocess.py
"""
import json
import re
from pathlib import Path

import nltk
from nltk import RegexpTokenizer

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT.parent / "corpus"      # corpus commun a toute l'equipe
OUT_FILE = ROOT / "processed" / "corpus.json"

DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652]")   # signes au-dessus / au-dessous des lettres
TATWEEL = "\u0640"                                          # le « ـ » d'allongement
NON_ARABIC = re.compile(r"[^\u0621-\u064A\s]")              # tout sauf lettres arabes et espaces
TOKENIZER = RegexpTokenizer(r"[\u0621-\u064A]+")            # TP2 : RegexpTokenizer


def normalize(text):
    """Sans diacritiques, sans tatweel, alif normalise."""
    text = DIACRITICS.sub("", text)
    text = text.replace(TATWEEL, "")
    text = re.sub("[آأإ]", "ا", text)
    return text


def _load_stopwords():
    try:
        from nltk.corpus import stopwords
        words = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        words = stopwords.words("arabic")
    return {normalize(w) for w in words}      # normalisees comme le texte


STOPWORDS = _load_stopwords()


def preprocess(doc):
    """Meme logique que preprocess(doc) du TP7. Retourne la liste des tokens d'un livre."""
    text = normalize(doc)
    text = NON_ARABIC.sub(" ", text)                         # lettres arabes seulement (re.sub, TP1)
    tokens = TOKENIZER.tokenize(text)                        # tokenisation (TP2)
    return [t for t in tokens if t not in STOPWORDS]         # sans stopwords (TP2)


def build_corpus():
    corpus = []
    for theme_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        for f in sorted(theme_dir.glob("*.txt")):
            tokens = preprocess(f.read_text(encoding="utf-8"))
            corpus.append({"id": f.stem, "theme": theme_dir.name, "text": " ".join(tokens)})
            print(f"{theme_dir.name}/{f.stem}: {len(tokens)} tokens")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    print(f"{len(corpus)} documents -> {OUT_FILE}")


if __name__ == "__main__":
    build_corpus()
