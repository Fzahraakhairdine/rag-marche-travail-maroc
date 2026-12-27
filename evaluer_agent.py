import csv, re, time
from rag_agentique import agent, REFUS

nombres = lambda t: set(re.findall(r"\d+(?:,\d+)?", t.replace(".", ",")))
lignes = []
for r in csv.DictReader(open("questions.csv", encoding="utf-8-sig"), delimiter=";"):
    t = time.time()
    res = agent.invoke({"question": r["question"]})
    a, rep = r["attendu"], res["reponse"]
    lignes.append({"question": r["question"], "attendu": a, "reponse": rep,
        "trouve": int(a in nombres(" ".join(c["texte"] for c in res["sources"]))) if a else "",
        "correct": int(a in nombres(rep)) if a else int(REFUS.rstrip(".") in rep),
        "secondes": round(time.time() - t)})
    print(len(lignes), lignes[-1]["correct"], rep[:100])
    with open("resultats_agent2.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, lignes[0].keys(), delimiter=";"); w.writeheader(); w.writerows(lignes)

dans = [x for x in lignes if x["attendu"]]
hors = [x for x in lignes if not x["attendu"]]
print("Recherche (chiffre dans les sources):", sum(x["trouve"] for x in dans), "/", len(dans))
print("Réponses avec le bon chiffre:", sum(x["correct"] for x in dans), "/", len(dans))
print("Refus corrects hors corpus:", sum(x["correct"] for x in hors), "/", len(hors))
print("Temps moyen (s):", round(sum(x["secondes"] for x in lignes) / len(lignes)))
