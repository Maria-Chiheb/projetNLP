"""
classifieurs_communs.py : code PARTAGE par les 4 etudiants (meme protocole pour tous).

Contenu extrait TEL QUEL du notebook de l'etudiant 3 (classifieurs et metriques codes a la
main, sans scikit-learn), plus le decoupage train/test par livre (a la main) et une fonction
qui lance les 5 classifieurs. Seul changement : le nombre de dimensions tirees au hasard
dans la foret vaut int(sqrt(nb_dimensions)) -> 10 pour word2vec (100 dimensions), comme avant.

Etape commune avant les classifieurs : X_train = normaliser_l2(X_train) ; X_test = normaliser_l2(X_test)

Utilisation dans un notebook :   from classifieurs_communs import *
"""
import math
import random
import numpy as np
from collections import Counter

GRAINE = 42

# ----- Parametres communs (fixes a l'avance, jamais regles sur le test) -----
K_KNN = 5                 # voisins du KNN
PROFONDEUR_ARBRE = 5      # profondeur maximale de l'arbre de décision
NB_ARBRES = 100           # nombre d'arbres de la forêt
PROFONDEUR_FORET = 5      # profondeur maximale des arbres de la forêt
TAUX_LR = 0.1             # taux d'apprentissage, régression logistique
ITER_LR = 1000            # nombre d'itérations, régression logistique
TAUX_SVM = 0.1            # taux d'apprentissage, SVM
ITER_SVM = 1000           # nombre d'itérations, SVM
LAMBDA_SVM = 0.01         # régularisation du SVM


# ----- KNN -----
def distance(a, b):
    return math.sqrt(np.sum((a - b) ** 2))

def knn_predire(X_train, y_train, X_test, k):
    predictions = []
    for x in X_test:
        distances = []
        for i in range(len(X_train)):
            distances.append((distance(x, X_train[i]), y_train[i]))
        distances.sort()
        compte = {}
        for j in range(k):
            etiquette = distances[j][1]
            compte[etiquette] = compte.get(etiquette, 0) + 1
        meilleur = None
        for j in range(k):     # en cas d'égalité, le voisin le plus proche gagne
            etiquette = distances[j][1]
            if meilleur is None or compte[etiquette] > compte[meilleur]:
                meilleur = etiquette
        predictions.append(meilleur)
    return predictions


# ----- Regression logistique et SVM (un-contre-tous) -----
def sigmoide(z):
    z = np.clip(z, -30, 30)
    return 1 / (1 + np.exp(-z))

def lr_entrainer(X, y01, taux, nb_iter):
    n = len(X)
    w = np.zeros(X.shape[1])
    b = 0.0
    for it in range(nb_iter):
        p = sigmoide(X.dot(w) + b)
        erreur = p - y01
        w = w - taux * X.T.dot(erreur) / n
        b = b - taux * np.mean(erreur)
    return w, b

def svm_entrainer(X, ypm, taux, nb_iter, lam):
    # SVM linéaire : perte charnière (hinge) + régularisation, descente de gradient
    n = len(X)
    w = np.zeros(X.shape[1])
    b = 0.0
    for it in range(nb_iter):
        grad_w = lam * w
        grad_b = 0.0
        for i in range(n):
            if ypm[i] * (X[i].dot(w) + b) < 1:
                grad_w = grad_w - ypm[i] * X[i] / n
                grad_b = grad_b - ypm[i] / n
        w = w - taux * grad_w
        b = b - taux * grad_b
    return w, b

def un_contre_tous_predire(methode, X_train, y_train, X_test, classes):
    scores = []     # un score par classe et par livre de test
    for c in classes:
        y01 = np.zeros(len(y_train))
        for i in range(len(y_train)):
            if y_train[i] == c:
                y01[i] = 1.0
        if methode == "lr":
            w, b = lr_entrainer(X_train, y01, TAUX_LR, ITER_LR)
        else:
            w, b = svm_entrainer(X_train, 2 * y01 - 1, TAUX_SVM, ITER_SVM, LAMBDA_SVM)
        scores.append(X_test.dot(w) + b)
    predictions = []
    for j in range(len(X_test)):
        meilleur = 0
        for c in range(len(classes)):
            if scores[c][j] > scores[meilleur][j]:
                meilleur = c
        predictions.append(classes[meilleur])
    return predictions


# ----- Arbre de decision et foret aleatoire (Gini) -----
def gini(etiquettes):
    n = len(etiquettes)
    compte = Counter(etiquettes)
    somme = 0
    for c in compte:
        somme = somme + (compte[c] / n) ** 2
    return 1 - somme

def choisir_dimensions(nb_dim, nb_choisies):
    if nb_choisies is None or nb_choisies >= nb_dim:
        return list(range(nb_dim))
    couples = []
    for j in range(nb_dim):
        couples.append((random.random(), j))
    couples.sort()
    dimensions = []
    for k in range(nb_choisies):
        dimensions.append(couples[k][1])
    return dimensions

def meilleure_coupure(X, y, dimensions):
    n = len(y)
    meilleur_gini = 2
    meilleure_dim = None
    meilleur_seuil = None
    for j in dimensions:
        valeurs = sorted(set(X[:, j].tolist()))
        for k in range(len(valeurs) - 1):
            seuil = (valeurs[k] + valeurs[k + 1]) / 2
            gauche = []
            droite = []
            for i in range(n):
                if X[i][j] <= seuil:
                    gauche.append(y[i])
                else:
                    droite.append(y[i])
            g = (len(gauche) * gini(gauche) + len(droite) * gini(droite)) / n
            if g < meilleur_gini:
                meilleur_gini = g
                meilleure_dim = j
                meilleur_seuil = seuil
    return meilleure_dim, meilleur_seuil

def construire_arbre(X, y, profondeur, profondeur_max, nb_dim_choisies):
    majoritaire = Counter(y).most_common(1)[0][0]
    if len(set(y)) == 1 or profondeur >= profondeur_max or len(y) < 2:
        return {"feuille": majoritaire}
    dimensions = choisir_dimensions(X.shape[1], nb_dim_choisies)
    j, seuil = meilleure_coupure(X, y, dimensions)
    if j is None:
        return {"feuille": majoritaire}
    idx_g = []
    idx_d = []
    for i in range(len(y)):
        if X[i][j] <= seuil:
            idx_g.append(i)
        else:
            idx_d.append(i)
    y_g = []
    for i in idx_g:
        y_g.append(y[i])
    y_d = []
    for i in idx_d:
        y_d.append(y[i])
    return {"dim": j, "seuil": seuil,
            "gauche": construire_arbre(X[idx_g], y_g, profondeur + 1, profondeur_max, nb_dim_choisies),
            "droite": construire_arbre(X[idx_d], y_d, profondeur + 1, profondeur_max, nb_dim_choisies)}

def predire_arbre(arbre, x):
    noeud = arbre
    while "feuille" not in noeud:
        if x[noeud["dim"]] <= noeud["seuil"]:
            noeud = noeud["gauche"]
        else:
            noeud = noeud["droite"]
    return noeud["feuille"]

def arbre_predire(X_train, y_train, X_test):
    arbre = construire_arbre(X_train, y_train, 0, PROFONDEUR_ARBRE, None)
    predictions = []
    for x in X_test:
        predictions.append(predire_arbre(arbre, x))
    return predictions

def foret_predire(X_train, y_train, X_test):
    random.seed(GRAINE)
    arbres = []
    for t in range(NB_ARBRES):
        indices = []
        for i in range(len(y_train)):
            indices.append(random.choice(range(len(y_train))))   # tirage avec remise
        Xb = X_train[indices]
        yb = []
        for i in indices:
            yb.append(y_train[i])
        arbres.append(construire_arbre(Xb, yb, 0, PROFONDEUR_FORET, int(math.sqrt(X_train.shape[1]))))
    predictions = []
    for x in X_test:
        votes = []
        for arbre in arbres:
            votes.append(predire_arbre(arbre, x))
        predictions.append(Counter(votes).most_common(1)[0][0])
    return predictions


# ----- Metriques (moyenne macro) -----
def calculer_metriques(y_vrai, y_pred, classes):
    n = len(y_vrai)
    bons = 0
    for i in range(n):
        if y_vrai[i] == y_pred[i]:
            bons = bons + 1
    precisions = []
    rappels = []
    f1s = []
    for c in classes:
        tp = 0
        fp = 0
        fn = 0
        for i in range(n):
            if y_pred[i] == c and y_vrai[i] == c:
                tp = tp + 1
            elif y_pred[i] == c and y_vrai[i] != c:
                fp = fp + 1
            elif y_pred[i] != c and y_vrai[i] == c:
                fn = fn + 1
        p = 0
        if tp + fp > 0:
            p = tp / (tp + fp)
        r = 0
        if tp + fn > 0:
            r = tp / (tp + fn)
        f1 = 0
        if p + r > 0:
            f1 = 2 * p * r / (p + r)
        precisions.append(p)
        rappels.append(r)
        f1s.append(f1)
    return {"accuracy": bons / n,
            "precision": sum(precisions) / len(classes),
            "recall": sum(rappels) / len(classes),
            "f1": sum(f1s) / len(classes)}

# ---------------------------------------------------------------------------
# Decoupage 2/3 entrainement - 1/3 test, par livre, a la main (comme le TP6).
# themes : liste du theme de chaque livre (dans l'ordre des livres du corpus).
# Pour CHAQUE theme : random.seed(42), un nombre aleatoire par livre, tri, le premier
# tiers va au test -> meme proportion de chaque theme dans train et test.
# ---------------------------------------------------------------------------
def decouper_train_test(themes, graine=GRAINE):
    train = []
    test = []
    for theme in sorted(set(themes)):
        random.seed(graine)
        couples = []
        for i in range(len(themes)):
            if themes[i] == theme:
                couples.append((random.random(), i))
        couples.sort()
        nb_test = len(couples) // 3
        for position in range(len(couples)):
            if position < nb_test:
                test.append(couples[position][1])
            else:
                train.append(couples[position][1])
    return train, test


def normaliser_l2(X):
    """Divise chaque ligne (chaque livre) par sa norme : etape COMMUNE aux 4 representations,
    appliquee AVANT les classifieurs (sinon les vecteurs TF-IDF, tres petits, empechent la
    descente de gradient et le KNN de fonctionner correctement)."""
    normes = np.sqrt((X ** 2).sum(axis=1, keepdims=True))
    normes[normes == 0] = 1.0
    return X / normes


def matrice_confusion(y_vrai, y_pred, classes):
    """Lignes = theme reel, colonnes = theme predit."""
    matrice = []
    for a in range(len(classes)):
        matrice.append([0] * len(classes))
    for i in range(len(y_vrai)):
        matrice[classes.index(y_vrai[i])][classes.index(y_pred[i])] += 1
    return matrice


# ---------------------------------------------------------------------------
# Les 5 classifieurs de l'article, dans l'ordre, avec les parametres communs
# ---------------------------------------------------------------------------
def predire_5_classifieurs(X_train, y_train, X_test):
    classes = sorted(set(y_train))
    predictions = {}
    predictions["SVM"] = un_contre_tous_predire("svm", X_train, y_train, X_test, classes)
    predictions["Arbre de décision"] = arbre_predire(X_train, y_train, X_test)
    predictions["Forêt aléatoire"] = foret_predire(X_train, y_train, X_test)
    predictions["KNN"] = knn_predire(X_train, y_train, X_test, K_KNN)
    predictions["Régression logistique"] = un_contre_tous_predire("lr", X_train, y_train, X_test, classes)
    return predictions
