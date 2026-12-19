
# ---------------------------------------------------------------------
# 1) LES OUTILS (bibliotheques) QU'ON UTILISE
# ---------------------------------------------------------------------
import csv        # lire et ecrire des fichiers .csv (des tableaux)
import io         # traiter des donnees en memoire comme si c'etait un fichier
import re         # expressions regulieres : chercher un "motif" dans du texte
import sys        # lire ce qu'on tape dans le terminal (utilise tout en bas)
import time       # faire des pauses entre les requetes
import zipfile    # ouvrir les fichiers .zip (un EPUB est en fait un zip)
from pathlib import Path             # manipuler des chemins de dossiers/fichiers
from urllib.parse import urljoin     # transformer "/books/12/" en lien complet

import requests                      # envoyer des requetes vers un site web
from bs4 import BeautifulSoup        # lire et explorer une page HTML
import cloudscraper
# ---------------------------------------------------------------------
# 2) CONFIGURATION : c'est ici que tu changes les reglages
# ---------------------------------------------------------------------

# Les themes a collecter : "nom du theme" -> "lien de sa page sur le site".
# Le nom du theme servira aussi de nom de dossier et d'ETIQUETTE pour le modele.
CATEGORIES = {
    "roman": "https://www.safahat.org/books/categories/novels/",
    "histoire": "https://www.safahat.org/books/categories/history/",
}

# Combien de livres on veut PAR THEME. Le sujet du projet demande au moins 25.
# On met 30 pour garder de la marge si certains livres n'ont pas de fichier.
BOOKS_PER_THEME = {"roman": 30, "histoire": 30}

# Nombre maximum de pages de la liste qu'on parcourt pour un theme.
MAX_PAGES_PER_THEME = 10

# Le "motif" qui reconnait le lien d'un vrai livre.
# Un vrai livre a un lien du type  https://www.safahat.org/books/70959593/
#   /books/   puis   \d+ (un ou plusieurs chiffres)   puis   /? (un / facultatif)   puis fin ($)
# Cela REFUSE : /books/categories/..., /books/collections/..., /books/series/...
BOOK_URL_REGEX = re.compile(r"/books/\d+/?$")

# Nom du parametre de page dans le lien (ex: ...?page=2).
# ATTENTION : sur ton essai, la page 2 n'a donne AUCUN nouveau livre, donc le site
# utilise probablement un autre systeme de pagination. Voir la fonction find_pagination().
PAGE_PARAM = "page"

# Pages ANNEXES a ignorer dans un EPUB (sources, glossaire, introduction...).
# Protocole commun du groupe : on garde seulement le CORPS du livre.
# On compare le nom du fichier (sans dossier ni extension) a ce motif : "0", "0.1", "0.2", "0_1"...
# ATTENTION : ce motif est une hypothese. Verifie-le avec inspect_epub(<lien d'un livre>)
# et corrige-le si les pages annexes ont un autre nom dans les EPUB.
ANNEX_REGEX = re.compile(r"^0([._-]\d+)*$")

OUT = Path("../corpus")   # le dossier ou on enregistre tout

DELAY = 2.0            # pause (en secondes) entre deux requetes : on reste poli avec le site

# "Carte de visite" envoyee au site. Sans User-Agent, certains sites refusent les robots.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (academic project USTHB NLP; contact: etudiant)",
    "Accept-Language": "ar,fr;q=0.8,en;q=0.5",   # on prefere l'arabe
}


# ---------------------------------------------------------------------
# 3) PETITES FONCTIONS UTILES
# ---------------------------------------------------------------------
def quota(theme):
    """Donne le nombre de livres voulus pour UN theme.
    Accepte soit un dictionnaire {"roman": 30, ...}, soit un seul nombre pour tous."""
    if isinstance(BOOKS_PER_THEME, dict):    # si c'est un dictionnaire...
        return BOOKS_PER_THEME[theme]        # ...on prend la valeur de ce theme
    return BOOKS_PER_THEME                   # ...sinon c'est le meme nombre pour tous


# Une "session" garde la meme connexion ouverte pour toutes les requetes (plus rapide)
session = requests.Session()
session.headers.update(HEADERS)              # on lui colle la carte de visite




# Crée un "scraper" qui imite un navigateur et gère Cloudflare
scraper = cloudscraper.create_scraper(
    browser={'browser': 'chrome', 'platform': 'windows', 'mobile': False}
)

def get(url, **kw):
    """Télécharge une page en contournant Cloudflare (3 essais)."""
    for attempt in range(3):
        try:
            r = scraper.get(url, timeout=60, **kw)
            r.raise_for_status()
            time.sleep(DELAY)
            return r
        except Exception as e:
            print(f"  [!] {url} -> {e} (essai {attempt + 1}/3)")
            time.sleep(DELAY * (attempt + 2))
    return None

# ---------------------------------------------------------------------
# 4) OUTILS D'EXPLORATION (pour comprendre la structure du site)
# ---------------------------------------------------------------------
def inspect(url):
    """Affiche tous les liens d'une page. Sert a trouver le bon motif d'URL."""
    r = get(url)                                          # telecharge la page
    if r is None:
        print("Page inaccessible (blocage anti-bot ?).")
        return
    soup = BeautifulSoup(r.text, "html.parser")           # transforme le HTML en objet explorable
    for a in soup.find_all("a", href=True):               # chaque balise <a> (lien) avec un href
        # urljoin complete les liens relatifs ; [:60] coupe le texte a 60 caracteres
        print(urljoin(url, a["href"]), "|", a.get_text(strip=True)[:60])


def find_pagination(url):
    """Aide pour trouver comment le site passe a la page suivante.
    Affiche les liens qui ressemblent a de la pagination (page, suivant, numeros...)."""
    r = get(url)
    if r is None:
        print("Page inaccessible.")
        return
    soup = BeautifulSoup(r.text, "html.parser")
    mots = ("page", "next", "suivant", "التالي", "المزيد", "more")
    trouve = False
    for a in soup.find_all("a", href=True):
        href = urljoin(url, a["href"])
        texte = a.get_text(strip=True)
        # un lien est "suspect" si son adresse ou son texte contient un de ces mots,
        # ou si son texte est juste un numero (1, 2, 3...)
        if any(m in href.lower() or m in texte.lower() for m in mots) or texte.isdigit():
            print(href, "|", texte[:40])
            trouve = True
    if not trouve:
        print("Aucun lien de pagination dans le HTML : le site charge sans doute la suite "
              "avec du JavaScript (bouton 'voir plus'). Regarde la page dans ton navigateur.")


# ---------------------------------------------------------------------
# 5) ETAPE 1 : FAIRE LA LISTE DES LIVRES
# ---------------------------------------------------------------------
def _find_next_url(soup, current_url):
    """Cherche un lien 'page suivante' dans le HTML."""
    for a in soup.find_all("a", href=True):
        texte = a.get_text(strip=True).lower()
        href = a["href"].lower()
        if any(k in texte or k in href for k in
               ["next", "suivant", "التالي", "المزيد", "more", "›", "»"]):
            return urljoin(current_url, a["href"])
    return None


def _candidate_page_urls(cat_url, page):
    """Essaie plusieurs formats d'URL de pagination (le site peut utiliser l'un ou l'autre)."""
    base = cat_url.rstrip("/")
    return [
        f"{cat_url}{page}/",                  # ← LE BON FORMAT (ex: /novels/2/)
        f"{cat_url}?page={page}",
        f"{base}/page/{page}/",
        f"{cat_url}?p={page}",
        f"{cat_url}?page_number={page}",
        f"{cat_url}?offset={(page-1)*20}",
    ]


def _extract_book_links(soup, page_url):
    """Renvoie les liens de livres trouvés dans une page HTML."""
    links = {}
    for a in soup.find_all("a", href=True):
        href = urljoin(page_url, a["href"])
        if BOOK_URL_REGEX.search(href):
            links[href] = a.get_text(strip=True)
    return links


def collect_links():
    """Collecte les liens des livres pour chaque thème, avec pagination robuste."""
    OUT.mkdir(exist_ok=True)
    result = {}

    for theme, cat_url in CATEGORIES.items():
        links = {}                        # tous les liens trouvés pour ce thème
        seen_pages = set()                # évite de boucler sur la même page
        next_url = cat_url                # on commence par la page 1
        page = 1

        while next_url and page <= MAX_PAGES_PER_THEME:
            if next_url in seen_pages:
                break
            seen_pages.add(next_url)

            r = get(next_url)
            if r is None:
                break

            soup = BeautifulSoup(r.text, "html.parser")
            new_links = _extract_book_links(soup, next_url)
            found = sum(1 for h in new_links if h not in links)
            links.update(new_links)

            print(f"[{theme}] page {page} ({next_url}) : "
                  f"{found} nouveaux (total {len(links)})")

            if found == 0:
                break
            if len(links) >= quota(theme) * 2:
                break

            # 1) essayer le lien "next" du HTML
            suivant = _find_next_url(soup, next_url)

            # 2) sinon, essayer les formats d'URL classiques
            if not suivant:
                for cand in _candidate_page_urls(cat_url, page + 1):
                    if cand in seen_pages:
                        continue
                    rc = get(cand)
                    if rc is None:
                        continue
                    sc_soup = BeautifulSoup(rc.text, "html.parser")
                    test_links = _extract_book_links(sc_soup, cand)
                    if any(h not in links for h in test_links):
                        suivant = cand
                        break

            next_url = suivant
            page += 1

        result[theme] = links
        with open(OUT / f"links_{theme}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["url", "titre"])
            w.writerows(links.items())
        print(f"== {theme} : {len(links)} liens collectés ==\n")

    return result


# ---------------------------------------------------------------------
# 6) ETAPE 2 : TROUVER LE FICHIER D'UN LIVRE, PUIS EXTRAIRE LE TEXTE
# ---------------------------------------------------------------------
def find_file_links(book_url):
    """Ouvre la page d'un livre et cherche un lien .epub et un lien .pdf.
    Renvoie (titre, lien_epub, lien_pdf) ; epub/pdf valent None s'ils n'existent pas."""
    r = get(book_url)
    if r is None:
        return None, None, None
    soup = BeautifulSoup(r.text, "html.parser")
    # Le vrai titre du livre = balise <title> de la page
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    epub = pdf = None                                  # on n'a encore rien trouve
    for a in soup.find_all("a", href=True):
        href = urljoin(book_url, a["href"])
        low = href.lower().split("?")[0]               # minuscules, sans ce qui suit un "?"
        if low.endswith(".epub") and not epub:         # premier lien .epub
            epub = href
        elif low.endswith(".pdf") and not pdf:         # premier lien .pdf
            pdf = href
    return title, epub, pdf


def _is_annex(path_in_zip):
    """Vrai si ce fichier de l'EPUB est une page annexe (nom du type 0, 0.1, 0.2...)."""
    base = path_in_zip.rsplit("/", 1)[-1]          # nom du fichier sans le dossier
    stem = base.rsplit(".", 1)[0] if "." in base else base   # sans la derniere extension
    # cas particulier : "0.1.xhtml" -> stem = "0.1" (on ne retire que la derniere extension)
    return bool(ANNEX_REGEX.match(stem))


def text_from_epub(data: bytes, skipped=None) -> str:
    """Extrait le texte du CORPS d'un EPUB (les pages annexes sont ignorees).
    Si on passe une liste `skipped`, on y ajoute les noms des fichiers ignores."""
    parts = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:      # ouvre le zip depuis la memoire
        names = sorted(n for n in z.namelist() if n.lower().endswith((".xhtml", ".html", ".htm")))
        for n in names:
            if _is_annex(n):                           # page annexe : on la saute
                if skipped is not None:
                    skipped.append(n)
                continue
            soup = BeautifulSoup(z.read(n), "html.parser")
            parts.append(soup.get_text(separator="\n"))   # garde le texte, enleve les balises
    return "\n".join(parts)                            # colle tous les chapitres ensemble


def inspect_epub(book_url):
    """Aide : liste les fichiers de l'EPUB d'un livre et indique lesquels sont consideres
    comme annexes. Sert a verifier/corriger ANNEX_REGEX."""
    title, epub, pdf = find_file_links(book_url)
    if not epub:
        print("Pas d'EPUB pour ce livre.")
        return
    r = get(epub)
    if r is None:
        print("Telechargement impossible.")
        return
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for n in sorted(z.namelist()):
            if n.lower().endswith((".xhtml", ".html", ".htm")):
                nb_mots = len(BeautifulSoup(z.read(n), "html.parser").get_text().split())
                marque = "ANNEXE (ignoree)" if _is_annex(n) else "corps"
                print(f"{marque:18s} {nb_mots:7d} mots  {n}")


def text_from_pdf(data: bytes) -> str:
    """Extrait le texte d'un PDF (plan B : l'arabe est moins bien extrait que dans un EPUB)."""
    from pypdf import PdfReader                        # importe ici : utile seulement si on a un PDF
    reader = PdfReader(io.BytesIO(data))
    return "\n".join((p.extract_text() or "") for p in reader.pages)   # texte de chaque page


# ---------------------------------------------------------------------
# 7) FONCTION PRINCIPALE : TELECHARGER TOUS LES LIVRES
# ---------------------------------------------------------------------
def download_all():
    meta_path = OUT / "metadata_etudiant2.csv"
    rows = []                                          # lignes du futur metadata.csv

    for theme in CATEGORIES:
        links_file = OUT / f"links_{theme}.csv"
        if not links_file.exists():                    # il faut avoir lance collect_links avant
            print(f"Lance d'abord collect_links() (fichier manquant : {links_file})")
            continue

        (OUT / theme).mkdir(parents=True, exist_ok=True)   # cree corpus/<theme>/
        with open(links_file, encoding="utf-8") as f:
            books = list(csv.DictReader(f))            # relit la liste des liens

        ok = 0                                         # nombre de livres reussis pour ce theme
        skips = {                                      # compteurs de rejets par cause
            "pas de fichier": 0,
            "telechargement echoue": 0,
            "extraction echouee": 0,
            "texte trop court": 0,
        }

        print(f"\n===== THEME : {theme} ({len(books)} liens a traiter) =====")

        for i, b in enumerate(books):
            if ok >= quota(theme):                     # on en a assez : on s'arrete
                print(f"  [stop] quota atteint ({ok}/{quota(theme)})")
                break

            print(f"  [{theme}] essai {i + 1}/{len(books)} : {b['url']}")

            title, epub, pdf = find_file_links(b["url"])
            # on prefere l'EPUB ; sinon le PDF ; sinon rien
            fmt, url = ("epub", epub) if epub else (("pdf", pdf) if pdf else (None, None))

            if not url:
                print(f"    [skip] pas de fichier EPUB/PDF : {b['url']}")
                skips["pas de fichier"] += 1
                continue

            r = get(url)                               # telecharge le fichier du livre
            if r is None:
                print(f"    [skip] telechargement echoue (reseau) : {url}")
                skips["telechargement echoue"] += 1
                continue

            try:
                annexes = []                               # pages annexes ignorees (EPUB seulement)
                text = text_from_epub(r.content, annexes) if fmt == "epub" else text_from_pdf(r.content)
                if annexes:
                    print(f"    [info] {len(annexes)} page(s) annexe(s) ignoree(s) : {annexes}")
            except Exception as e:                     # fichier illisible
                print(f"    [skip] extraction echouee ({e}) : {url}")
                skips["extraction echouee"] += 1
                continue

            nb_mots = len(text.split())
            if nb_mots < 2000:                         # moins de 2000 mots : trop court / extraction ratee
                print(f"    [skip] texte trop court ({nb_mots} mots) : {url}")
                skips["texte trop court"] += 1
                continue

            book_id = f"{theme}_{ok + 1:03d}"          # roman_001, roman_002, ...
            (OUT / theme / f"{book_id}.txt").write_text(text, encoding="utf-8")   # on enregistre
            rows.append([book_id, theme, title or b["titre"], b["url"], fmt])      # pour metadata.csv
            ok += 1
            print(f"    [OK] {book_id} ({fmt}, {nb_mots} mots)")

        # Resume a la fin de chaque theme
        print(f"\n== {theme}: {ok} livres telecharges ==")
        print(f"   skips : {skips}\n")

    # A la fin : on ecrit metadata.csv (un resume de tous les livres telecharges)
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "theme", "titre", "url", "format"])
        w.writerows(rows)
    print(f"metadata.csv ecrit avec {len(rows)} livres au total.")


# ---------------------------------------------------------------------
# 8) PERMET DE LANCER LE FICHIER DANS UN TERMINAL (facultatif)
# ---------------------------------------------------------------------
# Ce bloc ne s'execute QUE si on lance le fichier directement
# (python scraper_safahat.py links). Quand le notebook fait "import scraper_safahat",
# ce bloc est ignore : on recupere seulement les fonctions.
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "inspect" and len(sys.argv) > 2:
        inspect(sys.argv[2])
    elif cmd == "pagination" and len(sys.argv) > 2:
        find_pagination(sys.argv[2])
    elif cmd == "links":
        collect_links()
    elif cmd == "download":
        download_all()
    else:
        print(__doc__)