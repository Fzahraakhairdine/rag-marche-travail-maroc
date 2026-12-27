import csv
import rag
lignes = list(csv.DictReader(open("mesure_reponses.csv", encoding="utf-8-sig"), delimiter=";"))
with open("a_juger.txt", "w", encoding="utf-8") as f:
    for n, x in enumerate(lignes, 1):
        f.write(f"\n===== {n} [{x['categorie']}] {x['question']}\nATTENDU: {x['attendu']}\nREPONSE: {x['reponse']}\n")
        if rag.REFUS.rstrip(".") not in x["reponse"]:
            for i, c in enumerate(rag.chercher(x["question"]), 1):
                f.write(f"--- source [{i}] doc {c['doc']} page {c['page']+1}\n{c['texte'][:1200]}\n")
print("a_juger.txt cree :", len(lignes), "questions")
