import json, shutil, pathlib, numpy as np, fitz

# 1. BM25 : garder les nombres décimaux entiers
ancien = 'tok = lambda s: re.findall(r"\\w+", s.lower())'
nouveau = 'tok = lambda s: [t.replace(".", ",") for t in re.findall(r"\\d+(?:[.,]\\d+)?|\\w+", s.lower())]'
for nom in ("rag.py", "rag_agentique.py"):
    p = pathlib.Path(nom)
    s = p.read_text(encoding="utf-8")
    assert ancien in s or nouveau in s, nom + " : ligne introuvable"
    p.write_text(s.replace(ancien, nouveau), encoding="utf-8")

# 2. Tableaux : ajouter le texte situé juste au-dessus (titre, unité)
chunks = json.load(open("data/chunks.json", encoding="utf-8"))
if not pathlib.Path("data/chunks_avant_tableaux.json").exists():
    shutil.copy("data/chunks.json", "data/chunks_avant_tableaux.json")
    shutil.copy("data/texte.npy", "data/texte_avant_tableaux.npy")
idx, pdfs = [], {}
for i, c in enumerate(chunks):
    if c["type"] != "tableau" or c.get("contexte"):
        continue
    pdf = pdfs.setdefault(c["doc"], fitz.open(f"data/pdf/{c['doc']}.pdf"))
    page = pdf[c["page"]]
    x0, y0, x1, y1 = c["bbox"]
    zone = fitz.Rect(0, max(0, y0 - 90), page.rect.width, y0)
    titre = " ".join(page.get_text("text", clip=zone).split())[-250:]
    if titre:
        c["texte"] = f"Contexte du tableau : {titre}\n{c['texte']}"
        c["contexte"] = True
        idx.append(i)
print(len(idx), "tableaux avec contexte")

if idx:
    from sentence_transformers import SentenceTransformer
    bge = SentenceTransformer("BAAI/bge-m3", device="cpu")
    bge.max_seq_length = 1024
    V = np.load("data/texte.npy")
    V[idx] = bge.encode([chunks[i]["titre"] + "\n" + chunks[i]["texte"] for i in idx],
                        normalize_embeddings=True, batch_size=8, show_progress_bar=True)
    np.save("data/texte.npy", V)
    json.dump(chunks, open("data/chunks.json", "w", encoding="utf-8"), ensure_ascii=False)
for i in idx[:3]:
    print("-", chunks[i]["texte"].splitlines()[0][:150])
