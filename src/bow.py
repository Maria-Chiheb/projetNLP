"""
Representation 1 : sac de mots (Bag of Words), implementee A LA MAIN comme au TP7
(pas de CountVectorizer). Un livre = un vecteur de comptages NON normalises.

  1. build_vocabulary         : dictionnaire mot -> index, ordre alphabetique (TP7, partie 1)
  2. bow_vectoriser           : vecteur d'un document ; un mot absent du vocabulaire (OOV) est ignore
  3. bow_vectoriser_corpus    : matrice (n_documents x taille_du_vocabulaire)   (TP7, partie 2)

Pour que la comparaison avec le TF-IDF de l'etudiant 2 soit equitable :
  - le vocabulaire est limite aux max_features mots les plus FREQUENTS de l'entrainement
    (comme TfidfVectorizer(max_features=5000)) ; max_features=None donne le vocabulaire complet du TP7 ;
  - les mots d'une seule lettre sont ignores (TfidfVectorizer ne les compte pas non plus).
"""
import numpy as np

MIN_TOKEN_LEN = 2


def _tokens(doc):
    """Tokens retenus d'un document : on ignore les mots d'une seule lettre."""
    return [w for w in doc if len(w) >= MIN_TOKEN_LEN]


def build_vocabulary(corpus, min_df=1, max_features=None):
    """Dictionnaire mot -> index, ordre alphabetique (TP7, partie 1).
    corpus       : liste de documents, chaque document = liste de tokens (ENTRAINEMENT seulement).
    min_df       : un mot doit apparaitre dans au moins min_df documents (1 = tous les mots).
    max_features : si donne, on garde les max_features mots les plus frequents (frequence totale)."""
    freq, df = {}, {}
    for doc in corpus:
        toks = _tokens(doc)
        for w in toks:
            freq[w] = freq.get(w, 0) + 1
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    words = [w for w in freq if df[w] >= min_df]
    if max_features is not None and len(words) > max_features:
        words = sorted(words, key=lambda w: (-freq[w], w))[:max_features]   # egalites : ordre alphabetique
    words = sorted(words)                                                    # ordre alphabetique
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
    """Part des tokens du corpus (test) absents du vocabulaire : ce que le BoW ignore."""
    total = sum(len(_tokens(d)) for d in corpus)
    oov = sum(1 for d in corpus for w in _tokens(d) if w not in vocabulaire)
    return oov / total if total else 0.0


def unseen_rate(test_corpus, train_corpus):
    """Part des tokens du test qui n'apparaissent JAMAIS dans l'entrainement
    (les vrais mots inconnus, hors effet de la limite max_features)."""
    seen = {w for d in train_corpus for w in _tokens(d)}
    total = sum(len(_tokens(d)) for d in test_corpus)
    unseen = sum(1 for d in test_corpus for w in _tokens(d) if w not in seen)
    return unseen / total if total else 0.0
