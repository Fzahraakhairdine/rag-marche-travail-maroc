"""Extraction des courbes rétropolées : filtre couleur -> OCR -> trimestre déduit de la position."""
import json, os, re, shutil, sys, pathlib
import numpy as np, pytesseract
from PIL import Image
from scipy import ndimage

exe = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(exe):
    pytesseract.pytesseract.tesseract_cmd = exe
    os.environ["TESSDATA_PREFIX"] = os.path.abspath("tessdata")

def masque(rgb, couleur):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    if couleur == "rouge":
        return (r > 140) & (r - g > 60) & (r - b > 60)
    return (g > 90) & (g - r > 20) & (g - b > 30)

def valeurs(image, couleur):
    """Liste (x, texte) des étiquettes d'une couleur ; les courbes, trop larges, sont écartées."""
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    lab, _ = ndimage.label(masque(rgb, couleur), structure=np.ones((3, 3)))
    propre = np.zeros((h, w), bool)
    for n, (sy, sx) in enumerate(ndimage.find_objects(lab), 1):
        if sy.stop - sy.start < 0.05 * h and sx.stop - sx.start < 0.03 * w and sy.stop < 0.85 * h:
            propre[sy, sx] |= lab[sy, sx] == n
    # regrouper les chiffres d'une même étiquette, puis lire chaque étiquette seule
    blocs, _ = ndimage.label(ndimage.binary_dilation(propre, np.ones((3, int(w * 0.006) | 1))))
    res = []
    for sy, sx in ndimage.find_objects(blocs):
        zone = propre[sy, sx]
        if zone.shape[0] < 0.008 * h or zone.shape[1] < 0.008 * w:
            continue
        img = Image.fromarray(np.where(np.pad(zone, 12), 0, 255).astype(np.uint8))
        img = img.resize((img.width * 3, img.height * 3), Image.LANCZOS)
        t = pytesseract.image_to_string(img, lang="fra", config="--psm 7 -c tessedit_char_whitelist=0123456789,").strip()
        t = re.sub(r"\s", "", t)
        if re.fullmatch(r"\d{1,2},\d|\d{3,5}", t):
            res.append(((sx.start + sx.stop) / 2, t))
    return res

def extraire(chemin):
    image = Image.open(chemin)
    series = {c: valeurs(image, c) for c in ("rouge", "verte")}
    xs = [x for s in series.values() for x, _ in s]
    if len(xs) < 2 or max(xs) == min(xs):
        return {c: {} for c in series}
    x0, pas = min(xs), (max(xs) - min(xs)) / 35          # 36 trimestres : T1 2017 à T4 2025
    sortie = {}
    for c, s in series.items():
        colonnes = {}
        for x, t in s:
            colonnes.setdefault(int(round((x - x0) / pas)), []).append(t)
        sortie[c] = {k: v[0] for k, v in colonnes.items() if len(v) == 1}   # ambigu = ignoré
    return sortie

NOMS = {"248687_1": ("Taux de chômage (%)", "Taux de chômage strict (%)"),
        "248687_3": ("Taux d'activité (%)", "Taux de participation à la main-d'œuvre (%)"),
        "248687_4": ("Population au chômage (milliers)", "Population au chômage strict (milliers)"),
        "248687_5": ("Population active occupée (milliers)", "Population en emploi contre revenu (milliers)"),
        "248687_6": ("Population active (milliers)", "Main-d'œuvre (milliers)")}
VRAI = {"rouge": "10,7 9,3 10,6 10,6 10,5 9,3 9,3 9,4 9,1 8,1 9,4 10,2 10,5 12,3 12,7 12,2 12,5 12,8 11,8 11,9 "
                 "12,1 11,2 11,4 12,9 12,9 12,4 13,5 13,3 13,7 13,1 13,6 12,9 13,3 12,8 13,1 12,9".split(),
        "verte": "10,0 8,4 9,3 9,6 10,1 8,4 8,2 8,2 9,0 7,7 8,3 9,1 9,9 10,9 11,0 11,1 11,9 11,3 10,7 10,9 "
                 "11,5 10,2 10,1 11,8 12,2 10,8 11,6 12,0 12,5 11,2 11,5 11,0 11,8 11,1 10,3 11,5".split()}

def controle(s):
    justes = sum(s[c].get(k) == v for c in VRAI for k, v in enumerate(VRAI[c]))
    faux = sum(k in s[c] and s[c][k] != v for c in VRAI for k, v in enumerate(VRAI[c]))
    print(f"Contrôle page 2 : {justes} justes, {faux} fausses, {72 - justes - faux} absentes (sur 72)")

def passages(pages):
    nouveaux = []
    for p in pages:
        cle = f"248687_{p}"
        chemin = f"data/img/{cle}.png"
        if not os.path.exists(chemin):
            continue
        s = extraire(chemin)
        print(cle, "rouge :", len(s["rouge"]), "/36  verte :", len(s["verte"]), "/36")
        if p == 1:
            controle(s)
        if min(len(s["rouge"]), len(s["verte"])) < 30:
            print(cle, ": page écartée, extraction trop incomplète")
            continue
        noms = NOMS.get(cle)
        if not noms:
            img = Image.open(chemin)
            titre = " ".join(pytesseract.image_to_string(img.crop((0, 0, img.width, int(img.height * 0.1))), lang="fra").split())
            print(cle, "titre lu :", titre)
            titre = re.sub(r"[\s\d,]+$", "", titre); noms = (titre + " (courbe rouge)", titre + " (courbe verte)")
        for an in range(2017, 2026):
            lignes = []
            for c, nom in zip(("rouge", "verte"), noms):
                v = [f"T{t+1} {an} : {s[c][(an-2017)*4+t]}" for t in range(4) if (an-2017)*4+t in s[c]]
                if v:
                    lignes.append(f"{nom} en {an} : " + " ; ".join(v))
            if lignes:
                nouveaux.append({"page": p, "image": chemin, "texte":
                    f"Séries rétropolées selon la méthodologie EMO, année {an}. " + ". ".join(lignes) +
                    ". (Valeurs extraites automatiquement du graphique.)"})
    return nouveaux

def main():
    chunks = json.load(open("data/chunks.json", encoding="utf-8"))
    if any(c.get("courbe") for c in chunks):
        sys.exit("Déjà fait : rien à ajouter.")
    modele = next(c for c in chunks if c["doc"] == "248687")
    ajout = [{"doc": "248687", "titre": modele["titre"], "page": n["page"], "type": "figure", "texte": n["texte"],
              "bbox": next(c["bbox"] for c in chunks if c["image"] and f"248687_{n['page']}." in c["image"]),
              "methode": "EMO", "image": n["image"], "courbe": True} for n in passages(range(1, 7))]
    if "--essai" in sys.argv or not ajout:
        print(ajout[2]["texte"] if len(ajout) > 2 else "Rien extrait")
        return
    from sentence_transformers import SentenceTransformer
    shutil.copy("data/chunks.json", "data/chunks_avant_courbes.json")
    shutil.copy("data/texte.npy", "data/texte_avant_courbes.npy")
    bge = SentenceTransformer("BAAI/bge-m3", device="cpu")
    V = bge.encode([a["titre"] + "\n" + a["texte"] for a in ajout], normalize_embeddings=True, batch_size=8)
    np.save("data/texte.npy", np.vstack([np.load("data/texte.npy"), V]))
    json.dump(chunks + ajout, open("data/chunks.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(len(ajout), "passages ajoutés")

if __name__ == "__main__":
    main()


