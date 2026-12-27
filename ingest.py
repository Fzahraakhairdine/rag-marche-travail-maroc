import json, re, pathlib, fitz, ollama
from config import VLM

docs = json.loads(pathlib.Path("data/docs.json").read_text(encoding="utf-8"))
img_dir = pathlib.Path("data/img"); img_dir.mkdir(exist_ok=True)
f = pathlib.Path("data/chunks.json")
chunks = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
faits = {c["doc"] for c in chunks}

def voir(img, consigne):
    if VLM == "aucun": return ""
    r = ollama.chat(model=VLM, messages=[{"role": "user", "content": consigne, "images": [str(img)]}],
                    options={"temperature": 0})
    return r["message"]["content"]

def methode(titre, texte):
    t = titre + " " + texte
    if re.search(r"\bEMO\b|main.d.(œ|oe)uvre", t): return "EMO"
    if re.search(r"\bENE\b|enqu[eê]te nationale sur l.emploi", t, re.I): return "ENE"
    return "inconnue"

for ident, d in docs.items():
    if ident in faits: continue
    pdf = fitz.open(f"data/pdf/{ident}.pdf")
    meth = methode(d["titre"], " ".join(p.get_text() for p in pdf.pages(0, min(4, len(pdf)))))
    for n, page in enumerate(pdf):
        def add(type_, texte, bbox, image=None):
            chunks.append({"doc": ident, "titre": d["titre"], "page": n, "type": type_,
                           "texte": texte, "bbox": list(bbox), "methode": meth, "image": image})
        texte = page.get_text()
        png = img_dir / f"{ident}_{n}.png"
        if len(texte.strip()) < 50:  # page scannée : OCR par le modèle de vision
            page.get_pixmap(dpi=150).save(png)
            add("ocr", voir(png, "Transcris fidèlement tout le texte de cette page."), page.rect, str(png))
            continue
        for t in page.find_tables().tables:
            add("tableau", t.to_markdown(), t.bbox)
        buf, rect = "", None
        for x0, y0, x1, y1, txt, _, kind in page.get_text("blocks", sort=True):
            if kind != 0 or len(txt.strip()) < 20: continue
            r = fitz.Rect(x0, y0, x1, y1)
            buf += " " + " ".join(txt.split()); rect = r if rect is None else rect | r
            if len(buf) > 900:
                add("texte", buf.strip(), rect); buf, rect = "", None
        if buf: add("texte", buf.strip(), rect)
        # les graphiques HCP peuvent être vectoriels : on rend la page entière
        if re.search(r"(Graphique|Figure)\s*\d", texte):
            page.get_pixmap(dpi=130).save(png)
            desc = voir(png, "Décris en français les graphiques de cette page : titre, période, unité, "
                             "valeurs lisibles. N'invente aucun chiffre.")
            add("figure", desc or texte[:1500], page.rect, str(png))
    print(d["titre"], "->", len(chunks), "passages")
    pathlib.Path("data/chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
