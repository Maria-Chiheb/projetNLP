"""
Prepare les donnees de l'interface : lit corpus/ et resultats/ et ecrit interface/donnees.js.
Lancer depuis la racine du depot :   python interface/generer_donnees.py
Puis ouvrir interface/index.html dans le navigateur (aucune installation, aucun serveur).
Seulement open / json / os / csv (lecture) : aucun algorithme tout fait.
"""
import os
import csv
import json

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(RACINE, "corpus")
RESULTATS = os.path.join(RACINE, "resultats")

NOMS = {"economie": ("Économie", "اقتصاد"), "sciences_langage": ("Sciences du langage", "علوم اللغة"),
        "histoire": ("Histoire", "تاريخ"), "roman": ("Roman", "رواية"),
        "philosophy": ("Philosophie", "فلسفة"), "detective.fiction": ("Fiction policière", "قصص بوليسية"),
        "science_fiction": ("Science-fiction", "خيال علمي"), "psychologie": ("Psychologie", "علم النفس")}


def lire_lignes(chemin):
    """Lignes d'un CSV sous forme de dictionnaires (le module csv gere les titres qui contiennent des virgules)."""
    if not os.path.exists(chemin):
        return []
    f = open(chemin, encoding="utf-8", newline="")
    lignes = list(csv.DictReader(f))
    f.close()
    return lignes


def lire_json(chemin):
    f = open(chemin, encoding="utf-8")
    contenu = json.load(f)
    f.close()
    return contenu


def separer_titre(titre):
    morceaux = titre.split("|")
    if len(morceaux) >= 2:
        return morceaux[0].strip(), morceaux[1].strip()
    return titre.strip(), ""


def metadonnees(theme):
    """{nom du fichier sans .txt : titre, auteur, url} : les 4 etudiants n'ont pas le meme format."""
    infos = {}
    chemin = os.path.join(CORPUS, theme, "metadata.json")
    if os.path.exists(chemin):
        for livre in lire_json(chemin):
            infos[livre["id"]] = {"titre": livre.get("titre", livre.get("title", "")),
                                  "auteur": livre.get("auteur", ""), "url": livre.get("url", "")}
    chemin = os.path.join(CORPUS, "metadata_etudiant3.json")
    if os.path.exists(chemin):
        for livre in lire_json(chemin):
            if livre["theme"] == theme:
                titre, auteur = separer_titre(livre["titre"])
                infos[livre["fichier"][:-4]] = {"titre": titre, "auteur": auteur,
                                                "url": "https://www.safahat.org/books/" + livre["id_livre"] + "/"}
    for ligne in lire_lignes(os.path.join(CORPUS, "metadata_etudiant2.csv")):
        if ligne["theme"] == theme:
            titre, auteur = separer_titre(ligne["titre"])
            infos[ligne["id"]] = {"titre": titre, "auteur": auteur, "url": ligne["url"]}
    return infos


def extrait(texte, taille=700):
    """Un passage pris apres les premiers 5 % du livre (on evite la page de titre), coupe sur un espace."""
    debut = len(texte) // 20
    morceau = " ".join(texte[debut:debut + taille + 80].split())
    if len(morceau) > taille:
        morceau = morceau[:taille].rsplit(" ", 1)[0]
    return morceau + " …"


def main():
    ensemble = {}
    for ligne in lire_lignes(os.path.join(RESULTATS, "split_train_test.csv")):
        ensemble[ligne["id"]] = ligne["ensemble"]

    themes = []
    livres = []
    for theme in sorted(os.listdir(CORPUS)):
        dossier = os.path.join(CORPUS, theme)
        if not os.path.isdir(dossier):
            continue
        infos = metadonnees(theme)
        total = 0
        nb = 0
        for nom in sorted(os.listdir(dossier)):
            if not nom.endswith(".txt"):
                continue
            f = open(os.path.join(dossier, nom), encoding="utf-8")
            texte = f.read()
            f.close()
            identifiant = nom[:-4]
            info = infos.get(identifiant, {})
            mots = len(texte.split())
            livres.append({"id": identifiant, "theme": theme, "titre": info.get("titre", identifiant),
                           "auteur": info.get("auteur", ""), "url": info.get("url", ""), "mots": mots,
                           "ens": ensemble.get(identifiant, ""), "extrait": extrait(texte)})
            total = total + mots
            nb = nb + 1
        nom_fr, nom_ar = NOMS.get(theme, (theme, ""))
        themes.append({"cle": theme, "nom": nom_fr, "ar": nom_ar, "livres": nb, "mots": total})

    resultats = lire_lignes(os.path.join(RESULTATS, "results_comparaison_finale.csv"))
    for r in resultats:
        for cle in ["accuracy", "precision", "recall", "f1"]:
            r[cle] = float(r[cle])
    oov = []
    for r in lire_lignes(os.path.join(RESULTATS, "oov_comparaison_finale.csv")):
        oov.append({"representation": r["representation"], "pct": float(r["part_mots_test_hors_vocabulaire_pourcent"])})

    donnees = {"themes": themes, "livres": livres, "resultats": resultats, "oov": oov}
    f = open(os.path.join(RACINE, "interface", "donnees.js"), "w", encoding="utf-8")
    f.write("window.DONNEES = " + json.dumps(donnees, ensure_ascii=False) + ";\n")
    f.close()
    print(len(livres), "livres,", len(themes), "themes,", len(resultats), "lignes de resultats -> interface/donnees.js")


if __name__ == "__main__":
    main()
