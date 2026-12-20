"""
Interface du mini-projet NLP : classification thematique de livres arabes (Fondation Hindawi).

Elle permet de :
  1. consulter les corpus collectes (themes, livres, extrait du texte) ;
  2. visualiser les resultats (par representation, comparaison finale, mots hors vocabulaire).

Lancer depuis la racine du depot :   streamlit run interface/app.py
Elle lit directement les dossiers corpus/ et resultats/ : rien n'est recopie.
"""
import os
import json
import html
import streamlit as st
import matplotlib.pyplot as plt

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(RACINE, "corpus")
RESULTATS = os.path.join(RACINE, "resultats")

st.set_page_config(page_title="Classification de livres arabes", layout="wide")


# ------------------------------------------------------------------
# Fonctions utiles
# ------------------------------------------------------------------
def lire_csv(chemin):
    """Lit un fichier CSV (separe par des virgules) et renvoie une liste de dictionnaires."""
    if not os.path.exists(chemin):
        return []
    fichier = open(chemin, encoding="utf-8")
    lignes = fichier.read().strip().split("\n")
    fichier.close()
    colonnes = lignes[0].split(",")
    lignes_lues = []
    for ligne in lignes[1:]:
        valeurs = ligne.split(",")
        dictionnaire = {}
        for j in range(len(colonnes)):
            dictionnaire[colonnes[j]] = valeurs[j]
        lignes_lues.append(dictionnaire)
    return lignes_lues


def lire_resultats(chemin):
    """Resultats de classification : les nombres sont convertis en float."""
    lignes = lire_csv(chemin)
    for ligne in lignes:
        for cle in ["accuracy", "precision", "recall", "f1"]:
            if cle in ligne:
                ligne[cle] = float(ligne[cle])
    return lignes


def liste_themes():
    themes = []
    for nom in sorted(os.listdir(CORPUS)):
        if os.path.isdir(os.path.join(CORPUS, nom)):
            themes.append(nom)
    return themes


def separer_titre(titre):
    """Certains titres sont ecrits « titre | auteur | editeur » : on les separe."""
    morceaux = titre.split("|")
    if len(morceaux) >= 2:
        return morceaux[0].strip(), morceaux[1].strip()
    return titre.strip(), ""


def lire_metadonnees(theme):
    """Titre, auteur et adresse de chaque livre du theme (les 4 etudiants n'ont pas le meme format).
    Resultat : dictionnaire {nom du fichier sans .txt : {titre, auteur, url}}."""
    infos = {}

    # 1) metadata.json dans le dossier du theme (etudiants 1 et 4)
    chemin = os.path.join(CORPUS, theme, "metadata.json")
    if os.path.exists(chemin):
        fichier = open(chemin, encoding="utf-8")
        liste = json.load(fichier)
        fichier.close()
        for livre in liste:
            titre = livre.get("titre", livre.get("title", ""))
            infos[livre["id"]] = {"titre": titre, "auteur": livre.get("auteur", ""), "url": livre.get("url", "")}

    # 2) metadata_etudiant3.json (une entree par livre, avec le nom du fichier)
    chemin = os.path.join(CORPUS, "metadata_etudiant3.json")
    if os.path.exists(chemin):
        fichier = open(chemin, encoding="utf-8")
        liste = json.load(fichier)
        fichier.close()
        for livre in liste:
            if livre["theme"] == theme:
                titre, auteur = separer_titre(livre["titre"])
                infos[livre["fichier"][:-4]] = {"titre": titre, "auteur": auteur,
                                                "url": "https://www.safahat.org/books/" + livre["id_livre"] + "/"}

    # 3) metadata_etudiant2.csv (l'identifiant est le nom du fichier)
    for ligne in lire_csv(os.path.join(CORPUS, "metadata_etudiant2.csv")):
        if ligne["theme"] == theme:
            titre, auteur = separer_titre(ligne["titre"])
            infos[ligne["id"]] = {"titre": titre, "auteur": auteur, "url": ligne["url"]}
    return infos


@st.cache_data
def livres_du_theme(theme):
    """Liste des livres d'un theme : fichier, titre, auteur, nombre de mots, adresse."""
    infos = lire_metadonnees(theme)
    dossier = os.path.join(CORPUS, theme)
    livres = []
    for nom_fichier in sorted(os.listdir(dossier)):
        if nom_fichier.endswith(".txt"):
            identifiant = nom_fichier[:-4]
            fichier = open(os.path.join(dossier, nom_fichier), encoding="utf-8")
            texte = fichier.read()
            fichier.close()
            info = infos.get(identifiant, {})
            livres.append({"fichier": nom_fichier,
                           "titre": info.get("titre", identifiant),
                           "auteur": info.get("auteur", ""),
                           "mots": len(texte.split()),
                           "url": info.get("url", "")})
    return livres


@st.cache_data
def statistiques_corpus():
    stats = []
    for theme in liste_themes():
        livres = livres_du_theme(theme)
        total = 0
        for livre in livres:
            total = total + livre["mots"]
        stats.append({"theme": theme, "livres": len(livres), "mots": total, "moyenne": round(total / len(livres))})
    return stats


def texte_du_livre(theme, fichier):
    f = open(os.path.join(CORPUS, theme, fichier), encoding="utf-8")
    texte = f.read()
    f.close()
    return texte


def graphique_barres(titres_series, categories, valeurs, titre, ylabel="", ymax=1.05):
    """Barres groupees : valeurs[k][j] = valeur de la serie k pour la categorie j."""
    nb = len(titres_series)
    largeur = 0.8 / nb
    figure, axe = plt.subplots(figsize=(9, 4))
    for k in range(nb):
        positions = []
        for j in range(len(categories)):
            positions.append(j + (k - (nb - 1) / 2) * largeur)
        axe.bar(positions, valeurs[k], largeur, label=titres_series[k])
    axe.set_xticks(range(len(categories)))
    axe.set_xticklabels(categories, rotation=15)
    axe.set_ylim(0, ymax)
    axe.set_ylabel(ylabel)
    axe.set_title(titre)
    axe.legend()
    figure.tight_layout()
    return figure


def valeurs_par_modele(lignes, representation, metrique):
    """Les valeurs d'une metrique pour une representation, dans l'ordre des classifieurs."""
    valeurs = []
    for ligne in lignes:
        if ligne["representation"] == representation:
            valeurs.append(ligne[metrique])
    return valeurs


def noms_uniques(lignes, cle):
    noms = []
    for ligne in lignes:
        if ligne[cle] not in noms:
            noms.append(ligne[cle])
    return noms


# ------------------------------------------------------------------
# Pages
# ------------------------------------------------------------------
def page_accueil():
    st.title("Classification thématique de livres arabes")
    st.write("Mini-projet NLP, Master 2 HPC, USTHB. Données : Fondation Hindawi (https://www.safahat.org). "
             "On compare **4 représentations de textes** avec **5 classifieurs** pour classer des livres par thème.")
    stats = statistiques_corpus()
    nb_livres = 0
    for s in stats:
        nb_livres = nb_livres + s["livres"]
    colonnes = st.columns(4)
    colonnes[0].metric("Livres", nb_livres)
    colonnes[1].metric("Thèmes", len(stats))
    colonnes[2].metric("Représentations", 4)
    colonnes[3].metric("Classifieurs", 5)

    st.subheader("Qui a fait quoi")
    st.dataframe([
        {"Étudiant": 1, "Thèmes": "detective.fiction, philosophy", "Représentation": "Comptage de mots (BoW)"},
        {"Étudiant": 2, "Thèmes": "histoire, roman", "Représentation": "TF-IDF"},
        {"Étudiant": 3, "Thèmes": "science_fiction, psychologie", "Représentation": "Word2Vec"},
        {"Étudiant": 4, "Thèmes": "economie, sciences_langage", "Représentation": "Mots connus + repli sur les n-grammes (OOV)"},
    ], hide_index=True)

    lignes = lire_resultats(os.path.join(RESULTATS, "results_comparaison_finale.csv"))
    if len(lignes) > 0:
        meilleur = lignes[0]
        for ligne in lignes:
            if ligne["f1"] > meilleur["f1"]:
                meilleur = ligne
        st.subheader("Meilleur résultat de la comparaison finale")
        st.success(meilleur["representation"] + " avec " + meilleur["modele"] + " : F1 macro = " + str(meilleur["f1"]))
    st.info("Utilise le menu à gauche : **Corpus** pour consulter les livres, **Résultats**, **Comparaison finale** et **Mots hors vocabulaire** pour les résultats.")


def page_corpus():
    st.title("Consulter le corpus")
    stats = statistiques_corpus()

    st.subheader("Vue d'ensemble")
    colonne1, colonne2 = st.columns(2)
    noms = []
    nb_livres = []
    moyennes = []
    for s in stats:
        noms.append(s["theme"])
        nb_livres.append(s["livres"])
        moyennes.append(s["moyenne"])
    figure, axe = plt.subplots(figsize=(5, 3.2))
    axe.bar(noms, nb_livres, color="#4C72B0")
    axe.set_title("Nombre de livres par thème")
    axe.tick_params(axis="x", rotation=60)
    figure.tight_layout()
    colonne1.pyplot(figure)
    figure, axe = plt.subplots(figsize=(5, 3.2))
    axe.bar(noms, moyennes, color="#55A868")
    axe.set_title("Nombre moyen de mots par livre")
    axe.tick_params(axis="x", rotation=60)
    figure.tight_layout()
    colonne2.pyplot(figure)
    st.dataframe(stats, hide_index=True)

    st.subheader("Parcourir un thème")
    theme = st.selectbox("Thème", liste_themes())
    recherche = st.text_input("Rechercher dans les titres et les auteurs (facultatif)")
    livres = livres_du_theme(theme)
    affiches = []
    for livre in livres:
        if recherche.strip() == "" or recherche in livre["titre"] or recherche in livre["auteur"]:
            affiches.append(livre)
    st.write(len(affiches), "livre(s) sur", len(livres))
    tableau = []
    for livre in affiches:
        tableau.append({"Fichier": livre["fichier"], "Titre": livre["titre"], "Auteur": livre["auteur"], "Mots": livre["mots"]})
    st.dataframe(tableau, hide_index=True)

    if len(affiches) > 0:
        st.subheader("Lire un livre")
        choix = []
        for livre in affiches:
            choix.append(livre["fichier"] + " : " + livre["titre"])
        selection = st.selectbox("Livre", choix)
        livre = affiches[choix.index(selection)]
        longueur = st.slider("Nombre de caractères à afficher", 500, 5000, 1500, step=500)
        texte = texte_du_livre(theme, livre["fichier"])
        st.write("**" + livre["titre"] + "**", "|", livre["auteur"], "|", livre["mots"], "mots")
        if livre["url"] != "":
            st.markdown("[Voir le livre sur le site Hindawi](" + livre["url"] + ")")
        extrait = html.escape(texte[:longueur])
        st.markdown('<div dir="rtl" style="font-size:20px; line-height:2; text-align:right;">' + extrait + '...</div>',
                    unsafe_allow_html=True)


def afficher_resultats(lignes):
    representations = noms_uniques(lignes, "representation")
    representation = st.selectbox("Représentation", representations)
    selection = []
    for ligne in lignes:
        if ligne["representation"] == representation:
            selection.append(ligne)
    tableau = []
    for ligne in selection:
        tableau.append({"Classifieur": ligne["modele"], "Accuracy": ligne["accuracy"], "Précision": ligne["precision"],
                        "Rappel": ligne["recall"], "F1 macro": ligne["f1"]})
    st.dataframe(tableau, hide_index=True)
    modeles = []
    accuracys = []
    f1s = []
    for ligne in selection:
        modeles.append(ligne["modele"])
        accuracys.append(ligne["accuracy"])
        f1s.append(ligne["f1"])
    st.pyplot(graphique_barres(["Accuracy", "F1 macro"], modeles, [accuracys, f1s], representation + " : résultats par classifieur"))
    meilleur = selection[0]
    for ligne in selection:
        if ligne["f1"] > meilleur["f1"]:
            meilleur = ligne
    st.success("Meilleur classifieur : " + meilleur["modele"] + " (F1 macro = " + str(meilleur["f1"]) + ")")


def page_resultats():
    st.title("Résultats par représentation")
    cadre = st.radio("Cadre d'évaluation",
                     ["8 thèmes, mêmes livres pour tous (comparaison finale)", "2 thèmes par étudiant (première évaluation)"])
    if cadre.startswith("8"):
        lignes = lire_resultats(os.path.join(RESULTATS, "results_comparaison_finale.csv"))
    else:
        lignes = []
        for nom in ["results_bow.csv", "results_tfidf.csv", "results_word2vec.csv", "results_ngrammes.csv"]:
            lignes = lignes + lire_resultats(os.path.join(RESULTATS, "deux_themes", nom))
        st.warning("Chaque étudiant a classé **ses propres 2 thèmes** : ces scores ne se comparent pas entre eux (un thème facile donne 1,0 avec n'importe quelle méthode).")
    if len(lignes) == 0:
        st.error("Fichier de résultats introuvable dans resultats/.")
        return
    afficher_resultats(lignes)


def page_comparaison():
    st.title("Comparaison finale des 4 représentations")
    st.write("Mêmes livres, même découpage train/test, même prétraitement, mêmes classifieurs pour les 4 représentations.")
    lignes = lire_resultats(os.path.join(RESULTATS, "results_comparaison_finale.csv"))
    if len(lignes) == 0:
        st.error("Fichier results_comparaison_finale.csv introuvable dans resultats/.")
        return
    metriques = {"F1 macro": "f1", "Accuracy": "accuracy", "Précision": "precision", "Rappel": "recall"}
    choix = st.selectbox("Métrique", list(metriques.keys()))
    metrique = metriques[choix]
    representations = noms_uniques(lignes, "representation")
    modeles = noms_uniques(lignes, "modele")

    tableau = []
    for modele in modeles:
        ligne_tableau = {"Classifieur": modele}
        for representation in representations:
            for ligne in lignes:
                if ligne["representation"] == representation and ligne["modele"] == modele:
                    ligne_tableau[representation] = ligne[metrique]
        tableau.append(ligne_tableau)
    moyenne = {"Classifieur": "MOYENNE"}
    for representation in representations:
        somme = 0
        for modele in modeles:
            for ligne in lignes:
                if ligne["representation"] == representation and ligne["modele"] == modele:
                    somme = somme + ligne[metrique]
        moyenne[representation] = round(somme / len(modeles), 4)
    tableau.append(moyenne)
    st.dataframe(tableau, hide_index=True)

    valeurs = []
    for representation in representations:
        valeurs.append(valeurs_par_modele(lignes, representation, metrique))
    st.pyplot(graphique_barres(representations, modeles, valeurs, choix + " par classifieur et par représentation"))

    meilleur = lignes[0]
    for ligne in lignes:
        if ligne[metrique] > meilleur[metrique]:
            meilleur = ligne
    st.success("Meilleure combinaison (" + choix + ") : " + meilleur["representation"] + " avec " + meilleur["modele"] + " = " + str(meilleur[metrique]))
    st.caption("Attention : avec environ 76 livres de test, un livre change le score de plusieurs points. Un écart de moins de 3 à 4 points n'est pas fiable.")

    images = [("comparaison_finale.png", "Graphique de comparaison"), ("confusion_finale.png", "Matrices de confusion")]
    for nom_image, legende in images:
        chemin = os.path.join(RESULTATS, nom_image)
        if os.path.exists(chemin):
            with st.expander(legende):
                st.image(chemin)


def page_oov():
    st.title("Mots hors vocabulaire (OOV)")
    st.write("Un mot est « hors vocabulaire » quand la représentation ne le connaît pas : il est alors **ignoré**. "
             "La représentation de l'étudiant 4 découpe ces mots en n-grammes de lettres (`#وب`, `بال`, `الك`…), presque toujours connus : le mot n'est plus perdu.")
    lignes = lire_csv(os.path.join(RESULTATS, "oov_comparaison_finale.csv"))
    if len(lignes) == 0:
        st.error("Fichier oov_comparaison_finale.csv introuvable dans resultats/.")
        return
    noms = []
    valeurs = []
    tableau = []
    for ligne in lignes:
        noms.append(ligne["representation"])
        valeurs.append(float(ligne["part_mots_test_hors_vocabulaire_pourcent"]))
        tableau.append({"Représentation": ligne["representation"], "Mots du test hors vocabulaire (%)": float(ligne["part_mots_test_hors_vocabulaire_pourcent"])})
    st.dataframe(tableau, hide_index=True)
    figure, axe = plt.subplots(figsize=(7, 3.5))
    axe.bar(noms, valeurs, color="#C44E52")
    axe.set_ylabel("% des mots du test hors vocabulaire")
    axe.set_title("Part des mots du test ignorés ou inconnus")
    figure.tight_layout()
    st.pyplot(figure)

    variantes = lire_resultats(os.path.join(RESULTATS, "results_ngrammes_variantes.csv"))
    if len(variantes) > 0:
        st.subheader("Variantes de la représentation de l'étudiant 4 (2 thèmes)")
        st.write("Témoin (mots), n-grammes seuls, hybride, et repli proposé, sur les thèmes économie et sciences du langage.")
        tableau = []
        for ligne in variantes:
            tableau.append({"Version": ligne["representation"], "Classifieur": ligne["modele"], "Accuracy": ligne["accuracy"], "F1 macro": ligne["f1"]})
        st.dataframe(tableau, hide_index=True)


# ------------------------------------------------------------------
# Menu
# ------------------------------------------------------------------
st.sidebar.title("Menu")
page = st.sidebar.radio("Aller à", ["Accueil", "Corpus", "Résultats", "Comparaison finale", "Mots hors vocabulaire"])
st.sidebar.caption("Mini-projet NLP, M2 HPC, USTHB")

if page == "Accueil":
    page_accueil()
elif page == "Corpus":
    page_corpus()
elif page == "Résultats":
    page_resultats()
elif page == "Comparaison finale":
    page_comparaison()
else:
    page_oov()
