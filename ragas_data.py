import csv, json, rag
lignes = csv.DictReader(open("mesure_reponses.csv", encoding="utf-8-sig"), delimiter=";")
data = [{"user_input": x["question"], "response": x["reponse"],
         "retrieved_contexts": [rag.contexte([c]) for c in rag.chercher(x["question"])],
         "reference": x["question"] + " Reponse attendue : " + x["attendu"]}
        for x in lignes if x["categorie"] != "hors_corpus"]
json.dump(data, open("ragas_data.json", "w", encoding="utf-8"), ensure_ascii=False)
print(len(data), "questions")

