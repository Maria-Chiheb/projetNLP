"""
Verifie le corpus AVANT l'evaluation :
  - nombre de livres par theme (minimum exige : 25)
  - aucun livre present dans deux themes (meme identifiant)
Usage (depuis la racine du projet) :  python src/check_corpus.py
"""
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

themes = {d.name: sorted(f.stem for f in d.glob("*.txt")) for d in sorted(RAW.iterdir()) if d.is_dir()}
owners = defaultdict(list)
ok = True

print(f"{'theme':25s} livres")
for theme, ids in themes.items():
    flag = "" if len(ids) >= 25 else "   <-- MOINS DE 25 !"
    ok &= len(ids) >= 25
    print(f"{theme:25s} {len(ids):3d}{flag}")
    for i in ids:
        owners[i].append(theme)

dups = {i: t for i, t in owners.items() if len(t) > 1}
if dups:
    ok = False
    print("\nLIVRES PRESENTS DANS PLUSIEURS THEMES (a supprimer d'un des themes) :")
    for i, t in dups.items():
        print(f"  {i} : {', '.join(t)}")
print(f"\nTotal : {sum(len(v) for v in themes.values())} livres, {len(themes)} themes")
print("CORPUS OK" if ok else "CORPUS A CORRIGER")
