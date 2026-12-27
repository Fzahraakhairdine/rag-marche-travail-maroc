import csv, re
import rag_agentique as r

cibles = {"12,5", "16,7", "8,7"}
for q in csv.DictReader(open("questions.csv", encoding="utf-8-sig"), delimiter=";"):
    a = q["attendu"]
    if a not in cibles:
        continue
    res = r.agent.invoke({"question": q["question"]})
    src = res["sources"]
    motif = r"(?<![\d,])" + a + r"(?![\d])"
    print("\n=====", q["question"], "| attendu", a)
    for e in res["etapes"]:
        print("  ", e)
    for i, c in enumerate(src, 1):
        visible = c["texte"][:1200 if len(src) <= 3 else 800]
        print(f"  [{i}] p.{c['page']+1} {c['titre'][-30:]} | dans le passage: {bool(re.search(motif, c['texte']))}"
              f" | vu par le modele: {bool(re.search(motif, visible))}")
    print("  REPONSE:", res["reponse"])
