"""
Collecte automatique de livres arabes depuis safahat.org (Fondation Hindawi).
Outils utilises : requests + BeautifulSoup + re + json  (TP1).

Structure du site (verifiee) :
  - Categorie : https://www.safahat.org/books/categories/<slug>/<page>/   (20 livres / page)
  - Livre     : https://www.safahat.org/books/<id>/                       (liste des chapitres)
  - Chapitre  : https://www.safahat.org/books/<id>/<n>/                   (texte du chapitre)
Le PDF/ePub demande un compte : on lit donc les chapitres en HTML.

Usage :
  python src/scrape_hindawi.py --inspect https://www.safahat.org/books/16928272/1/
  python src/scrape_hindawi.py --themes detective.fiction philosophy --n 30
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
BASE = "https://www.safahat.org"
HEADERS = {"User-Agent": "Mozilla/5.0 (projet academique USTHB - NLP)"}

PAUSE = 0.7          # secondes entre deux requetes (politesse envers le site)
MIN_WORDS = 5000     # on ignore les livres trop courts
MAX_CHAPTERS = 80    # on ignore les livres tres longs (temps de collecte)

# Phrases du gabarit du site (menu, pied de page) a ne jamais garder
BOILERPLATE = [
    "جميع الحقوق محفوظة لمؤسسة هنداوي",
    "مؤسسة غير هادفة للربح",
    "قم بتسجيل الدخول ليبدأ التحميل",
    "لديك حساب",
]
ARABIC_LETTERS = re.compile(r"[\u0621-\u064A]")
# Pages ANNEXES du site (sources, glossaire, introduction...) : /books/<id>/0/, /0.1/, /0.2/ ...
# Protocole commun : on ne garde que le CORPS du livre (chapitres 1, 2, 3 ...).
ANNEX_REGEX = re.compile(r"^0([._-]\d+)*$")


def get_soup(url, retries=3):
    """Requete HTTP + analyse HTML (TP1 : requests.get puis BeautifulSoup)."""
    for i in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                r.encoding = "utf-8"
                return BeautifulSoup(r.text, "html.parser")
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    return None


def list_books(theme, n_needed):
    """Retourne les identifiants des livres d'une categorie (pages 1, 2, ...)."""
    ids, page = [], 1
    while len(ids) < n_needed * 3 and page <= 30:   # marge : certains livres seront rejetes
        soup = get_soup(f"{BASE}/books/categories/{theme}/{page}/")
        if soup is None:
            break
        links = soup.find_all("a", href=re.compile(r"/books/\d+/?$"))
        found = [re.search(r"/books/(\d+)", a["href"]).group(1) for a in links]
        new = [b for b in dict.fromkeys(found) if b not in ids]
        if not new:
            break
        ids += new
        page += 1
        time.sleep(PAUSE)
    return ids


def list_chapters(book_id):
    """Retourne (titre, numeros des chapitres du CORPS du livre). Les pages annexes /0.x/ sont ignorees."""
    soup = get_soup(f"{BASE}/books/{book_id}/")
    if soup is None:
        return None, []
    title = soup.title.string.split("|")[0].strip() if soup.title and soup.title.string else book_id
    nums = set()
    for a in soup.find_all("a", href=re.compile(rf"/books/{book_id}/[\d._-]+/?$")):
        seg = re.search(rf"/books/{book_id}/([\d._-]+)", a["href"]).group(1)
        if ANNEX_REGEX.match(seg):          # garde-fou : annexe (0, 0.1, 0.2 ...) -> ignoree
            continue
        if seg.isdigit():                   # chapitre du corps : numero entier >= 1
            nums.add(int(seg))
    return title, sorted(nums)


def extract_paragraphs(soup):
    """Garde uniquement les paragraphes situes APRES le titre <h1> du chapitre
    (le menu du site est avant) et s'arrete des qu'on atteint le pied de page."""
    h1 = soup.find_all("h1")
    start = h1[-1] if h1 else None
    candidates = start.find_all_next("p") if start else soup.find_all("p")
    parts = []
    for p in candidates:
        t = p.get_text(" ", strip=True)
        if any(b in t for b in BOILERPLATE):
            break                                    # pied de page : fin du texte du livre
        if len(ARABIC_LETTERS.findall(t)) < 15:      # ignore liens et textes tres courts
            continue
        parts.append(t)
    return parts


def chapter_text(book_id, num):
    """Extrait le texte d'un chapitre."""
    soup = get_soup(f"{BASE}/books/{book_id}/{num}/")
    if soup is None:
        return ""
    return "\n".join(extract_paragraphs(soup))


def scrape_theme(theme, n_target):
    out_dir = RAW_DIR / theme
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    done = {m["id"] for m in metadata}

    print(f"[{theme}] recherche des livres ...")
    candidates = list_books(theme, n_target)
    print(f"[{theme}] {len(candidates)} candidats, {len(done)} deja collectes")

    for book_id in candidates:
        if len(metadata) >= n_target:
            break
        if book_id in done:
            continue
        title, chapters = list_chapters(book_id)
        time.sleep(PAUSE)
        if not chapters or len(chapters) > MAX_CHAPTERS:
            print(f"  - {book_id} ignore ({len(chapters)} chapitres)")
            continue
        texts = []
        for c in chapters:
            texts.append(chapter_text(book_id, c))
            time.sleep(PAUSE)
        full = "\n".join(t for t in texts if t)
        n_words = len(full.split())
        if n_words < MIN_WORDS:
            print(f"  - {book_id} ignore ({n_words} mots)")
            continue
        (out_dir / f"{book_id}.txt").write_text(full, encoding="utf-8")
        metadata.append({
            "id": book_id, "title": title, "theme": theme,
            "url": f"{BASE}/books/{book_id}/", "n_chapters": len(chapters), "n_words": n_words,
        })
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  + {book_id} '{title}' : {len(chapters)} chapitres, {n_words} mots "
              f"({len(metadata)}/{n_target})")

    if len(metadata) < 25:
        print(f"[{theme}] ATTENTION : {len(metadata)} livres < 25 (minimum exige)")


def inspect(url):
    """TP1, tache 1 : sauvegarder le HTML pour analyser la structure des balises."""
    soup = get_soup(url)
    path = ROOT / "data" / "inspect.html"
    path.write_text(soup.prettify(), encoding="utf-8")
    print("HTML sauvegarde dans", path)
    print("Nb de <p> :", len(soup.find_all("p")))
    for p in soup.find_all("p")[:5]:
        print("-", p.get_text(" ", strip=True)[:80])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--themes", nargs="+", help="slugs des categories, ex: detective.fiction philosophy")
    ap.add_argument("--n", type=int, default=30, help="livres par theme (>= 25)")
    ap.add_argument("--inspect", help="URL d'une page a sauvegarder pour inspection")
    a = ap.parse_args()
    if a.inspect:
        inspect(a.inspect)
    elif a.themes:
        for th in a.themes:
            scrape_theme(th, a.n)
    else:
        ap.print_help()
