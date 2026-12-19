"""
Pretraitement du texte arabe, sur le modele de preprocess(doc) du TP7 :
minuscules (sans objet en arabe) -> suppression ponctuation -> tokenisation
-> suppression des stopwords -> stemming.
Outils des TP : re (TP1), RegexpTokenizer + stopwords (TP2).
Stemming : optionnel (USE_STEMMING), desactive par defaut : les stemmers du TP2 sont pour l'anglais.
Ce module est COMMUN aux 4 etudiants.
"""
import json
import re
from pathlib import Path

import nltk
from nltk import RegexpTokenizer
from nltk.stem.isri import ISRIStemmer

ROOT = Path(__file__).resolve().parents[1]
# Le TP2 ne couvre que des stemmers ANGLAIS (Porter, Lancaster) : par fidelite aux TP,
# le stemming arabe est DESACTIVE par defaut. Mettre True pour tester ISRIStemmer (NLTK).
USE_STEMMING = False
RAW_DIR = ROOT / "data" / "raw"
OUT_FILE = ROOT / "data" / "processed" / "corpus.json"

DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")  # tachkil
NON_ARABIC = re.compile(r"[^\u0621-\u064A\s]")      # ponctuation, chiffres, latin
TOKENIZER = RegexpTokenizer(r"[\u0621-\u064A]+")    # TP2 : RegexpTokenizer
_stemmer = ISRIStemmer() if USE_STEMMING else None
_stem_cache = {}


def normalize(text):
    """Normalisation orthographique de l'arabe."""
    text = DIACRITICS.sub("", text)
    text = text.replace("\u0640", "")                # tatwil (kashida)
    text = re.sub("[إأآٱ]", "ا", text)               # formes de l'alif -> ا
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


def _load_stopwords():
    try:
        from nltk.corpus import stopwords
        words = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        from nltk.corpus import stopwords
        words = stopwords.words("arabic")
    return {normalize(w) for w in words}


STOPWORDS = _load_stopwords()


def stem(token):
    global _stemmer
    if _stemmer is None:
        _stemmer = ISRIStemmer()
    if token not in _stem_cache:
        _stem_cache[token] = _stemmer.stem(token)
    return _stem_cache[token]


def preprocess(doc, use_stemming=USE_STEMMING):
    """Meme logique que preprocess(doc) du TP7. Retourne la liste de tokens."""
    text = normalize(doc)
    text = NON_ARABIC.sub(" ", text)                 # suppression ponctuation (re.sub, TP1)
    tokens = TOKENIZER.tokenize(text)                # tokenisation (TP2)
    tokens = [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
    if use_stemming:
        tokens = [stem(t) for t in tokens]
    return tokens


def build_corpus(use_stemming=USE_STEMMING):
    corpus = []
    for theme_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        for f in sorted(theme_dir.glob("*.txt")):
            tokens = preprocess(f.read_text(encoding="utf-8"), use_stemming)
            corpus.append({"id": f.stem, "theme": theme_dir.name, "text": " ".join(tokens)})
            print(f"{theme_dir.name}/{f.stem}: {len(tokens)} tokens")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
    print(f"{len(corpus)} documents -> {OUT_FILE}")


if __name__ == "__main__":
    build_corpus()
