"""python mesurer.py recherche : Hit@K, Recall@K, MRR et ablation (sans LLM)
   python mesurer.py reponses  : réponses, refus et temps (avec LLM, reprend où il s'est arrêté)"""
import csv, pathlib, re, sys, time
import numpy as np
import rag

def lire(f):
    brut = pathlib.Path(f).read_bytes()
    try:
        texte = brut.decode("utf-8-sig")
    except UnicodeDecodeError:  # CSV enregistré par Excel
        texte = brut.decode("cp1252")
    sep = ";" if ";" in texte.splitlines()[0] else ","
    return list(csv.DictReader(texte.splitlines(keepends=True), delimiter=sep))

def ecrire(f, lignes):
    with open(f, "w", newline="", encoding="utf-8-sig") as h:
        w = csv.DictWriter(h, lignes[0].keys(), delimiter=";"); w.writeheader(); w.writerows(lignes)

def pages(q):
    d = [x.strip() for x in q["doc"].split("|") if x.strip()]
    p = [x.strip() for x in q["page"].split("|") if x.strip()]
    if len(d) == 1:
        d = d * len(p)
    assert len(d) == len(p), "doc/page incohérents : " + q["question"]
    return {(a, int(b)) for a, b in zip(d, p)}

def rrf(*listes):
    score = {}
    for liste in listes:
        for r, i in enumerate(liste, 1):
            score[i] = score.get(i, 0) + 1 / (60 + r)
    return sorted(score, key=score.get, reverse=True)

def reclasser(q, cand):
    cand = list(cand)
    s = rag.reranker.predict([(q, rag.chunks[i]["titre"] + "\n" + rag.chunks[i]["texte"]) for i in cand])
    return [cand[j] for j in np.argsort(-s)]

def classements(q):
    dense = [int(i) for i in np.argsort(-(rag.V @ rag.bge.encode(q, normalize_embeddings=True)))[:20]]
    lex = [int(i) for i in np.argsort(-rag.bm25.get_scores(rag.tok(q)))[:20]]
    r = {"A dense seul": dense, "B BM25 seul": lex, "C dense + BM25 (RRF)": rrf(dense, lex),
         "D C avec cross-encoder": reclasser(q, set(dense) | set(lex))}
    img = set()
    if rag.images:
        ordre = np.argsort(-(rag.I @ rag.clip.encode(q, normalize_embeddings=True)))[:3]
        top = {rag.images[i] for i in ordre}
        img = {i for i, c in enumerate(rag.chunks) if c["type"] in ("figure", "ocr") and c["image"] in top}
    r["E D avec images (système)"] = reclasser(q, set(dense) | set(lex) | img)
    return r

def recherche(questions):
    evaluables = [q for q in questions if q["doc"].strip() and q["page"].strip()]
    assert evaluables, "Aucune question avec doc et page remplis."
    res = []
    for n, q in enumerate(evaluables, 1):
        bons = pages(q)
        for config, ordre in classements(q["question"]).items():
            trouves = [(rag.chunks[i]["doc"], rag.chunks[i]["page"] + 1) for i in ordre[:10]]
            rang = next((k for k, p in enumerate(trouves, 1) if p in bons), 0)
            ligne = {"config": config, "categorie": q["categorie"], "question": q["question"],
                     "MRR@10": 1 / rang if rang else 0}
            for k in (1, 3, 5, 10):
                ligne[f"Hit@{k}"] = int(0 < rang <= k)
                ligne[f"Recall@{k}"] = len(bons & set(trouves[:k])) / len(bons)
            res.append(ligne)
        print(n, "/", len(evaluables))
    ecrire("mesure_recherche.csv", res)
    print("\nQuestions évaluées :", len(evaluables))
    for config in dict.fromkeys(x["config"] for x in res):
        l = [x for x in res if x["config"] == config]
        print(f"{config:28}", "  ".join(f"{m}={np.mean([x[m] for x in l]):.2f}"
              for m in ("Hit@1", "Hit@3", "Recall@3", "Recall@10", "MRR@10")))

def reponses(questions):
    f = pathlib.Path("mesure_reponses.csv")
    faits = lire(f) if f.exists() else []
    deja = {x["question"] for x in faits}
    for q in questions:
        hors, a = q["categorie"] == "hors_corpus", q["attendu"].strip()
        if q["question"] in deja or not (hors or a):
            continue
        t = time.time()
        rep = rag.agent.invoke({"question": q["question"]})["reponse"]
        refus = rag.REFUS.rstrip(".") in rep
        texte = re.sub(r"\[\d+\]", "", rep).replace(".", ",").lower()
        present = all(re.search(r"(?<!\d)(?<!\d,)" + re.escape(x.strip().replace(".", ",").lower()) + r"(?!,?\d)", texte)
                      for x in a.split("|")) if a else False
        faits.append({"categorie": q["categorie"], "question": q["question"], "attendu": a, "reponse": rep,
                      "auto": int(refus if hors else present and not refus),
                      "correct_manuel": "", "fidele_manuel": "", "secondes": round(time.time() - t)})
        ecrire(f, faits)
        print(len(faits), q["categorie"], faits[-1]["auto"], rep[:80])
    assert faits, "Aucune question remplie."
    print()
    for c in dict.fromkeys(x["categorie"] for x in faits):
        l = [x for x in faits if x["categorie"] == c]
        print(f"{c:22} {sum(int(x['auto']) for x in l)}/{len(l)}")
    print("Temps moyen (s):", round(np.mean([int(x["secondes"]) for x in faits])))

questions = lire("questions_test.csv")
{"recherche": recherche, "reponses": reponses}[sys.argv[1]](questions)
