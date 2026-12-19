"""
Verifie le corpus AVANT le pretraitement et l'evaluation :
  - au moins 25 livres par theme (minimum exige par l'enonce)
  - aucun livre present dans deux themes : meme nom de fichier, OU meme identifiant de livre
    dans l'URL safahat.org (lue dans metadata.json / metadata*.csv), meme si les fichiers n'ont pas le meme nom.
Usage (depuis la racine du projet) :  python src/check_corpus.py
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "corpus"
MIN_BOOKS = 25

themes = {d.name: sorted(f.stem for f in d.glob("*.txt")) for d in sorted(RAW.iterdir()) if d.is_dir()}
ok = True


def site_book_id(url):
    m = re.search(r"/books/(\d+)", url or "")
    return m.group(1) if m else None


# identifiant du livre sur le site -> themes ou il apparait (a partir des metadonnees)
site_owners = defaultdict(set)
for meta in RAW.rglob("metadata*.json"):
    for row in json.loads(meta.read_text(encoding="utf-8")):
        bid = site_book_id(row.get("url"))
        if bid and row.get("theme"):
            site_owners[bid].add(row["theme"])
for meta in RAW.rglob("metadata*.csv"):
    with open(meta, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bid = site_book_id(row.get("url"))
            if bid and row.get("theme"):
                site_owners[bid].add(row["theme"])

print(f"{'theme':25s} livres")
file_owners = defaultdict(list)
for theme, ids in themes.items():
    flag = "" if len(ids) >= MIN_BOOKS else f"   <-- MOINS DE {MIN_BOOKS} !"
    ok &= len(ids) >= MIN_BOOKS
    print(f"{theme:25s} {len(ids):3d}{flag}")
    for i in ids:
        file_owners[i].append(theme)

dups = {i: t for i, t in file_owners.items() if len(t) > 1}
site_dups = {b: sorted(t) for b, t in site_owners.items() if len(t) > 1}
if dups:
    ok = False
    print("\nMEME NOM DE FICHIER DANS PLUSIEURS THEMES (a supprimer d'un des themes) :")
    for i, t in dups.items():
        print(f"  {i} : {', '.join(t)}")
if site_dups:
    ok = False
    print("\nMEME LIVRE (meme URL safahat.org) DANS PLUSIEURS THEMES (a supprimer d'un des themes) :")
    for b, t in site_dups.items():
        print(f"  livre {b} : {', '.join(t)}")
print(f"\nTotal : {sum(len(v) for v in themes.values())} livres, {len(themes)} themes")
print("CORPUS OK" if ok else "CORPUS A CORRIGER")
sys.exit(0 if ok else 1)
