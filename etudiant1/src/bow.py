"""
Representation 1 : Bag of Words, implementee a la main (TP7, partie 2).
"""
import numpy as np


def build_vocabulary(corpus, min_df=1):
    """Dictionnaire mot -> index, ordre alphabetique (TP7, partie 1).
    min_df : un mot doit apparaitre dans au moins min_df documents."""
    df = {}
    for doc in corpus:
        for w in set(doc):
            df[w] = df.get(w, 0) + 1
    words = sorted(w for w, c in df.items() if c >= min_df)
    return {w: i for i, w in enumerate(words)}


def bow_vectoriser(doc, vocabulaire):
    """Vecteur de comptage NON normalise d'un document (liste de tokens).
    Les mots absents du vocabulaire (OOV) sont ignores."""
    vec = np.zeros(len(vocabulaire), dtype=np.float32)
    for w in doc:
        idx = vocabulaire.get(w)
        if idx is not None:
            vec[idx] += 1
    return vec


def bow_vectoriser_corpus(corpus, vocabulaire):
    """Matrice BoW (n_documents x taille_vocabulaire)."""
    return np.array([bow_vectoriser(doc, vocabulaire) for doc in corpus])


def oov_rate(corpus, vocabulaire):
    """Part des tokens du corpus absents du vocabulaire (mesure de l'impact des OOV)."""
    total = sum(len(d) for d in corpus)
    oov = sum(1 for d in corpus for w in d if w not in vocabulaire)
    return oov / total if total else 0.0
