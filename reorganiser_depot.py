"""
reorganiser_depot.py : range le depot projetNLP selon la structure du projet.

A lancer UNE SEULE FOIS, a la RACINE du depot (apres un `git pull`) :
    python reorganiser_depot.py

Ce que le script fait :
  1. renomme les dossiers : Zhor_TFIDF -> etudiant2_tfidf, etud3 -> etudiant3_word2vec,
     etudiant4 -> etudiant4_ngrammes
  2. rassemble les livres des themes dans UN SEUL dossier : corpus/<theme>/
  3. garde UNE SEULE copie de classifieurs_communs.py, a la racine
  4. rassemble les resultats (CSV, JSON, graphiques) dans resultats/
  5. corrige les chemins dans le code pour que tout continue a fonctionner
  6. cree .gitignore, requirements.txt, interface/ et rapport/ (le README.md se copie a la racine a part)
Les deplacements utilisent `git mv` (l'historique est conserve). Rien n'est supprime en dehors des
copies identiques de classifieurs_communs.py et du dossier __pycache__.
Apres le script :  git add -A  puis  git commit  puis  git push
"""
import json
import os
import shutil
import subprocess
import sys


# ---------------------------------------------------------------------------
# Petits outils
# ---------------------------------------------------------------------------
def dans_git():
    r = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True)
    return r.returncode == 0


GIT = False


def deplacer(source, destination):
    """Deplace un fichier ou un dossier (git mv si possible, sinon renommage simple).
    Si le dossier est utilise par un autre programme (Windows), on s'arrete proprement."""
    if not os.path.exists(source):
        if os.path.exists(destination):
            print("   (deja fait)       ", destination)
        else:
            print("   (absent, ignore)  ", source)
        return
    dossier = os.path.dirname(destination)
    if dossier != "":
        os.makedirs(dossier, exist_ok=True)
    if os.path.exists(destination):
        print("  !! la destination existe deja, rien n'est ecrase :", destination)
        print("     (la source", source, "est toujours la : verifie a la main, puis supprime-la si elle est en double)")
        return
    if GIT:
        r = subprocess.run(["git", "mv", source, destination], capture_output=True, text=True)
        if r.returncode == 0:
            print("  ", source, "->", destination)
            return
    try:
        os.rename(source, destination)
    except OSError as erreur:
        print("\n  !! IMPOSSIBLE de deplacer", source, "->", destination)
        print("     Raison :", erreur)
        print("     Un autre programme utilise ce dossier. Ferme VS Code (ou ouvre-le sur la racine du depot),")
        print("     les onglets de notebooks, les noyaux Jupyter, l'Explorateur et tout terminal place dans ce dossier,")
        print("     puis RELANCE le script : il reprend la ou il s'est arrete.")
        sys.exit(1)
    print("  ", source, "->", destination)


def supprimer_fichier(chemin):
    if not os.path.exists(chemin):
        return
    if GIT:
        r = subprocess.run(["git", "rm", "-q", "-f", chemin], capture_output=True, text=True)
        if r.returncode == 0:
            print("   supprime :", chemin)
            return
    os.remove(chemin)
    print("   supprime :", chemin)


def lire(chemin):
    f = open(chemin, encoding="utf-8")
    texte = f.read()
    f.close()
    return texte


def ecrire(chemin, texte):
    f = open(chemin, "w", encoding="utf-8", newline="\n")
    f.write(texte)
    f.close()


def remplacer_texte(chemin, couples):
    """couples = liste de (ancien, nouveau). Relancer le script ne change rien : un remplacement
    deja fait (le nouveau texte est deja present) est ignore."""
    if not os.path.exists(chemin):
        print("  !! fichier introuvable :", chemin)
        return
    texte = lire(chemin)
    modifie = False
    manquants = []
    for ancien, nouveau in couples:
        if nouveau in texte:
            continue                      # deja fait
        if ancien in texte:
            texte = texte.replace(ancien, nouveau)
            modifie = True
        else:
            manquants.append(ancien)
    if modifie:
        ecrire(chemin, texte)
        print("   corrige :", chemin)
    elif len(manquants) == 0:
        print("   (deja corrige)  ", chemin)
    for ancien in manquants:
        print("  !! motif non trouve dans", chemin, ":", ancien[:60])


def remplacer_notebook(chemin, couples):
    """Meme principe que remplacer_texte, sur le code des cellules de code d'un notebook."""
    if not os.path.exists(chemin):
        print("  !! notebook introuvable :", chemin)
        return
    f = open(chemin, encoding="utf-8")
    nb = json.load(f)
    f.close()
    modifie = False
    manquants = []
    for ancien, nouveau in couples:
        tout = ""
        for cellule in nb["cells"]:
            if cellule["cell_type"] == "code":
                tout = tout + "".join(cellule["source"]) + "\n"
        if nouveau in tout:
            continue                      # deja fait
        if ancien not in tout:
            manquants.append(ancien)
            continue
        for cellule in nb["cells"]:
            if cellule["cell_type"] != "code":
                continue
            source = "".join(cellule["source"])
            if ancien in source:
                cellule["source"] = source.replace(ancien, nouveau).splitlines(True)
                modifie = True
    if modifie:
        f = open(chemin, "w", encoding="utf-8", newline="\n")
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")
        f.close()
        print("   corrige :", chemin)
    elif len(manquants) == 0:
        print("   (deja corrige)  ", chemin)
    for ancien in manquants:
        print("  !! motif non trouve :", ancien[:60])


AJOUT_SYS_PATH_NOTEBOOK = ('import sys\nsys.path.append("..")      # classifieurs_communs.py est a la racine du depot\n'
                           'from classifieurs_communs import *')


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main():
    global GIT
    for ancien, nouveau in [("Zhor_TFIDF", "etudiant2_tfidf"), ("etud3", "etudiant3_word2vec"),
                            ("etudiant4", "etudiant4_ngrammes"), ("etudiant1_bow", "etudiant1_bow")]:
        if not os.path.isdir(ancien) and not os.path.isdir(nouveau):
            print("Lance ce script a la RACINE du depot (ni", ancien, "ni", nouveau, "trouves).")
            sys.exit(1)
    GIT = dans_git()
    print("git detecte :", GIT)

    print("\n1) Renommer les dossiers")
    deplacer("Zhor_TFIDF", "etudiant2_tfidf")
    deplacer("etud3", "etudiant3_word2vec")
    deplacer("etudiant4", "etudiant4_ngrammes")

    print("\n2) Corpus : un seul dossier corpus/<theme>/")
    os.makedirs("corpus", exist_ok=True)
    deplacer("etudiant2_tfidf/corpus/histoire", "corpus/histoire")
    deplacer("etudiant2_tfidf/corpus/roman", "corpus/roman")
    deplacer("etudiant2_tfidf/corpus/links_histoire.csv", "corpus/links_histoire.csv")
    deplacer("etudiant2_tfidf/corpus/links_roman.csv", "corpus/links_roman.csv")
    deplacer("etudiant2_tfidf/corpus/metadata.csv", "corpus/metadata_etudiant2.csv")
    deplacer("etudiant3_word2vec/corpus/psychologie", "corpus/psychologie")
    deplacer("etudiant3_word2vec/corpus/science_fiction", "corpus/science_fiction")
    deplacer("etudiant3_word2vec/corpus/metadata.json", "corpus/metadata_etudiant3.json")
    deplacer("etudiant1_bow/raw/detective.fiction", "corpus/detective.fiction")
    deplacer("etudiant1_bow/raw/philosophy", "corpus/philosophy")
    # le dossier corpus/ de l'etudiant 4 ne contient pas encore de livres : on ne garde que la fiche vide
    supprimer_fichier("etudiant4_ngrammes/corpus/metadata.json")

    print("\n3) Une seule copie de classifieurs_communs.py, a la racine")
    deplacer("etudiant1_bow/src/classifieurs_communs.py", "classifieurs_communs.py")
    supprimer_fichier("etudiant2_tfidf/classifieurs_communs.py")
    supprimer_fichier("etudiant3_word2vec/classifieurs_communs.py")

    print("\n4) Resultats : tout dans resultats/")
    os.makedirs("resultats", exist_ok=True)
    deplacer("etudiant1_bow/results/results_bow.csv", "resultats/results_bow.csv")
    deplacer("etudiant1_bow/results/bow_confusion.json", "resultats/bow_confusion.json")
    deplacer("etudiant1_bow/results/bow_details.json", "resultats/bow_details.json")
    deplacer("etudiant1_bow/results/complements_bow.txt", "resultats/complements_bow.txt")
    deplacer("etudiant1_bow/results/figures/bow_comparison.png", "resultats/bow_comparison.png")
    deplacer("etudiant1_bow/results/figures/bow_confusion.png", "resultats/bow_confusion.png")
    deplacer("etudiant2_tfidf/results_tfidf.csv", "resultats/results_tfidf.csv")
    deplacer("etudiant2_tfidf/comparaison_tfidf.png", "resultats/comparaison_tfidf.png")
    deplacer("etudiant2_tfidf/confusion_tfidf.png", "resultats/confusion_tfidf.png")
    deplacer("etudiant3_word2vec/results_word2vec.csv", "resultats/results_word2vec.csv")
    deplacer("etudiant3_word2vec/resultats_word2vec.png", "resultats/resultats_word2vec.png")
    deplacer("etudiant3_word2vec/confusion_word2vec.png", "resultats/confusion_word2vec.png")

    print("\n5) Nettoyage : __pycache__")
    if os.path.isdir("etudiant1_bow/src/__pycache__"):
        if GIT:
            subprocess.run(["git", "rm", "-r", "-q", "-f", "--cached", "etudiant1_bow/src/__pycache__"],
                           capture_output=True, text=True)
        shutil.rmtree("etudiant1_bow/src/__pycache__")
        print("   supprime : etudiant1_bow/src/__pycache__")

    print("\n5b) Supprimer les dossiers devenus vides")
    for vide in ["etudiant2_tfidf/corpus", "etudiant3_word2vec/corpus", "etudiant1_bow/raw",
                 "etudiant1_bow/results/figures", "etudiant1_bow/results"]:
        if os.path.isdir(vide) and len(os.listdir(vide)) == 0:
            os.rmdir(vide)
            print("   supprime :", vide)

    print("\n6) Corriger les chemins dans le code")
    # ----- etudiant 1 (scripts dans etudiant1_bow/src, corpus dans ../corpus)
    src = "etudiant1_bow/src/"
    remplacer_texte(src + "preprocess.py", [
        ('RAW_DIR = ROOT / "data" / "raw"', 'RAW_DIR = ROOT.parent / "corpus"      # corpus commun a toute l\'equipe'),
        ('OUT_FILE = ROOT / "data" / "processed" / "corpus.json"', 'OUT_FILE = ROOT / "processed" / "corpus.json"'),
        ("data/raw/<theme>", "../corpus/<theme>"),
        ("data/processed/corpus.json", "processed/corpus.json"),
    ])
    remplacer_texte(src + "check_corpus.py", [
        ('RAW = ROOT / "data" / "raw"', 'RAW = ROOT.parent / "corpus"'),
    ])
    remplacer_texte(src + "scrape_hindawi.py", [
        ('RAW_DIR = ROOT / "data" / "raw"', 'RAW_DIR = ROOT.parent / "corpus"'),
        ('path = ROOT / "data" / "inspect.html"', 'path = ROOT / "inspect.html"'),
    ])
    ajout_chemin = ('sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   '
                    '# classifieurs_communs.py est a la racine du depot\n')
    remplacer_texte(src + "evaluate_bow.py", [
        ("import json\nimport os\n", "import json\nimport os\nimport sys\n"),
        ("from bow import bow_vectoriser_corpus", ajout_chemin + "from bow import bow_vectoriser_corpus"),
        ('CORPUS = os.path.join(RACINE, "data", "processed", "corpus.json")',
         'CORPUS = os.path.join(RACINE, "processed", "corpus.json")'),
        ('SPLIT = os.path.join(RACINE, "data", "split_train_test.csv")',
         'SPLIT = os.path.join(RACINE, "split_train_test.csv")'),
        ('RESULTATS = os.path.join(RACINE, "results")',
         'RESULTATS = os.path.join(os.path.dirname(RACINE), "resultats")      # resultats/ a la racine du depot'),
        ('FIGURES = os.path.join(RESULTATS, "figures")', "FIGURES = RESULTATS"),
        ("data/processed/corpus.json", "processed/corpus.json"),
        ("data/split_train_test.csv", "split_train_test.csv"),
        ("results/results_bow.csv, results/bow_confusion.json", "resultats/results_bow.csv, resultats/bow_confusion.json"),
        ("results/bow_details.json, results/figures/bow_comparison.png, bow_confusion.png",
         "resultats/bow_details.json, resultats/bow_comparison.png, bow_confusion.png"),
    ])
    remplacer_texte(src + "complements_bow.py", [
        ("import os\n", "import os\nimport sys\n"),
        ("from bow import bow_vectoriser_corpus", ajout_chemin + "from bow import bow_vectoriser_corpus"),
        ("results/complements_bow.txt", "resultats/complements_bow.txt"),
    ])
    remplacer_texte("etudiant1_bow/README.md", [
        ("data/raw/", "../corpus/"),
        ("data/processed/", "processed/"),
        ("data/split_train_test.csv", "split_train_test.csv"),
        ("results/figures/", "../resultats/"),
        ("results/", "../resultats/"),
    ])

    # ----- etudiant 2 (notebook + scraper)
    remplacer_notebook("etudiant2_tfidf/projet_tfidf.ipynb", [
        ('CORPUS_DIR = "corpus"', 'CORPUS_DIR = "../corpus"'),
        ("from classifieurs_communs import *", AJOUT_SYS_PATH_NOTEBOOK),
        ('"results_tfidf.csv"', '"../resultats/results_tfidf.csv"'),
        ('"comparaison_tfidf.png"', '"../resultats/comparaison_tfidf.png"'),
        ('"confusion_tfidf.png"', '"../resultats/confusion_tfidf.png"'),
    ])
    remplacer_texte("etudiant2_tfidf/scraper_safahat.py", [
        ('OUT = Path("corpus")', 'OUT = Path("../corpus")'),
        ('meta_path = OUT / "metadata.csv"', 'meta_path = OUT / "metadata_etudiant2.csv"'),
    ])

    # ----- etudiant 3 (notebook)
    remplacer_notebook("etudiant3_word2vec/Etudiant3_word2vec.ipynb", [
        ('"corpus/metadata.json"', '"../corpus/metadata_etudiant3.json"'),
        ('"corpus"', '"../corpus"'),
        ("from classifieurs_communs import *", AJOUT_SYS_PATH_NOTEBOOK),
        ('"results_word2vec.csv"', '"../resultats/results_word2vec.csv"'),
        ('"resultats_word2vec.png"', '"../resultats/resultats_word2vec.png"'),
        ('"confusion_word2vec.png"', '"../resultats/confusion_word2vec.png"'),
    ])

    # ----- etudiant 4 (notebook de collecte + representation)
    remplacer_notebook("etudiant4_ngrammes/etudiant4_repli_oov.ipynb", [
        ('"corpus/metadata.json"', '"../corpus/metadata_etudiant4.json"'),
        ('"corpus/"', '"../corpus/"'),
        ('"results_ngrammes.csv"', '"../resultats/results_ngrammes.csv"'),
    ])

    print("\n7) Fichiers a la racine et dossiers vides")
    ecrire(".gitignore", "__pycache__/\n*.pyc\n.ipynb_checkpoints/\n.DS_Store\n")
    ecrire("requirements.txt", "requests\nbeautifulsoup4\nnltk\nnumpy\nmatplotlib\ngensim\n")
    for dossier in ["interface", "rapport"]:
        os.makedirs(dossier, exist_ok=True)
        ecrire(os.path.join(dossier, ".gitkeep"), "")
    print("\nTermine. Verifie avec :  git status")
    print("Puis :  git add -A   git commit -m \"Reorganisation du depot\"   git push")


if __name__ == "__main__":
    main()
