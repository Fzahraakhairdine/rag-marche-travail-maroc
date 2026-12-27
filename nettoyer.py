import json, re, hashlib, pathlib, shutil, fitz
p = pathlib.Path("data/docs.json")
b = pathlib.Path("data/docs_brut.json")
if not b.exists(): shutil.copy(p, b)
docs = json.loads(b.read_text(encoding="utf-8"))
gardes, vus, total, graph = {}, set(), 0, 0
for i, d in docs.items():
    f = pathlib.Path(f"data/pdf/{i}.pdf")
    h = hashlib.md5(f.read_bytes()).hexdigest()
    pages = [page.get_text() for page in fitz.open(f)]
    t = "".join(pages)
    arabe = len(re.findall("[\u0600-\u06ff\ufb50-\ufeff]", t))
    if h in vus or arabe > 0.3 * max(len(re.findall(r"\w", t)), 1):
        print("RETIRE", i, d["titre"][:60]); continue
    vus.add(h); gardes[i] = d
    n = sum(bool(re.search(r"(Graphique|Figure)\s*\d", x)) for x in pages)
    total += len(pages); graph += n
    print(i, len(pages), "pages,", n, "avec graphiques |", d["titre"][:60])
p.write_text(json.dumps(gardes, ensure_ascii=False, indent=1), encoding="utf-8")
print("TOTAL:", len(gardes), "documents,", total, "pages,", graph, "avec graphiques")
