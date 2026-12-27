import csv
lire = lambda f: list(csv.DictReader(open(f, encoding="utf-8-sig"), delimiter=";"))
a, b = lire("resultats_avant_nettoyage.csv"), lire("resultats.csv")
diff = [x["question"] for x, y in zip(a, b) if x["reponse"] != y["reponse"]]
print("Reponses differentes :", len(diff), "/", len(a))
for q in diff:
    print("-", q)
