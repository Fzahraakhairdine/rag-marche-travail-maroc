# questions.csv (séparateur ;) : question;doc;page   (doc et page vides = question hors corpus)
import csv, time
from rag import agent, chercher, REFUS

hits, refus, temps = [], [], []
for r in csv.DictReader(open("questions.csv", encoding="utf-8-sig"), delimiter=";"):
    t = time.time(); res = agent.invoke({"question": r["question"]}); temps.append(time.time() - t)
    if r["doc"]:
        rang = next((i for i, c in enumerate(chercher(r["question"]), 1)
                     if c["doc"] == r["doc"] and c["page"] + 1 == int(r["page"])), 0)
        hits.append(1 / rang if rang else 0)
    refus.append((REFUS in res["reponse"]) == (not r["doc"]))
    print(r["question"], "->", res["reponse"][:200], "\n")
if hits:
    print("Hit@5:", sum(h > 0 for h in hits) / len(hits), "MRR:", sum(hits) / len(hits))
print("Décision répondre/refuser correcte:", sum(refus) / len(refus))
print("Temps moyen (s):", sum(temps) / len(temps))
