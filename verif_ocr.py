import json, html, pathlib, os
chunks = json.load(open("data/chunks.json", encoding="utf-8"))
ocr = [c for c in chunks if c["type"] == "ocr"]
lignes = []
for n, c in enumerate(ocr, 1):
    img = c["image"].replace("\\", "/")
    lignes.append(f"<h3>{n}. {img} ({len(c['texte'])} caracteres)</h3><div style='display:flex;gap:20px'>"
                  f"<img src='{img}' style='width:50%'><p dir='auto' style='width:50%'>{html.escape(c['texte']) or '(vide)'}</p></div><hr>")
pathlib.Path("verif_ocr.html").write_text("<meta charset='utf-8'>" + "".join(lignes), encoding="utf-8")
print(len(ocr), "pages")
