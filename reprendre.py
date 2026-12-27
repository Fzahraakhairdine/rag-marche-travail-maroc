import csv, re, time, shutil, pathlib, filecmp
F, ancien, v1 = map(pathlib.Path, ("resultats_v2.csv", "resultats.csv", "resultats_v1.csv"))
if not F.exists() and ancien.exists() and v1.exists() and not filecmp.cmp(ancien, v1, shallow=False):
    shutil.copy(ancien, F)
lignes = list(csv.DictReader(open(F, encoding="utf-8-sig"), delimiter=";")) if F.exists() else []
questions = list(csv.DictReader(open("questions.csv", encoding="utf-8-sig"), delimiter=";"))
print("Deja faites :", len(lignes), "/", len(questions))

if len(lignes) < len(questions):
    from rag import agent, REFUS
    nombres = lambda t: set(re.findall(r"\d+(?:,\d+)?", t.replace(".", ",")))
    for r in questions[len(lignes):]:
        t = time.time()
        res = agent.invoke({"question": r["question"]})
        a, rep = r["attendu"], res["reponse"]
        lignes.append({"question": r["question"], "attendu": a, "reponse": rep,
            "trouve": int(a in nombres(" ".join(c["texte"] for c in res["sources"]))) if a else "",
            "correct": int(a in nombres(rep)) if a else int(REFUS.rstrip(".") in rep),
            "secondes": round(time.time() - t)})
        with open(F, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, lignes[0].keys(), delimiter=";"); w.writeheader(); w.writerows(lignes)
        print(len(lignes), lignes[-1]["correct"], lignes[-1]["secondes"], "s", rep[:80])

dans = [x for x in lignes if x["attendu"]]
hors = [x for x in lignes if not x["attendu"]]
print("Recherche:", sum(int(x["trouve"]) for x in dans), "/", len(dans))
print("Bon chiffre:", sum(int(x["correct"]) for x in dans), "/", len(dans))
print("Refus corrects:", sum(int(x["correct"]) for x in hors), "/", len(hors))
print("Temps moyen (s):", round(sum(int(x["secondes"]) for x in lignes) / len(lignes)))
