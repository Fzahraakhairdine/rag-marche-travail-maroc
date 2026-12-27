import json, os, re, numpy as np, ollama
from typing import TypedDict
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from langgraph.graph import StateGraph, START, END
from config import LLM, EMB_DEVICE
import temporal_consistency as tc

MAX_REFORMULATIONS = 1
REFUS = "Je ne trouve pas cette information dans le corpus."

chunks = json.load(open("data/chunks.json", encoding="utf-8"))
tok = lambda s: [t.replace(".", ",") for t in re.findall(r"\d+(?:[.,]\d+)?|\w+", s.lower())]
bm25 = BM25Okapi([tok(c["titre"] + " " + c["texte"]) for c in chunks])
bge = SentenceTransformer("BAAI/bge-m3", device=EMB_DEVICE)
reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", device=EMB_DEVICE, max_length=512)
V = np.load("data/texte.npy")
images = json.load(open("data/images.json"))
if images and os.path.exists("data/images.npy"):
    I = np.load("data/images.npy")
    clip = SentenceTransformer("sentence-transformers/clip-ViT-B-32-multilingual-v1", device=EMB_DEVICE)
else:
    images = []

def llm(prompt, json_=False, n=250):
    r = ollama.chat(model=LLM, messages=[{"role": "user", "content": prompt}],
                    format="json" if json_ else "",
                    options={"temperature": 0, "num_ctx": 4096, "num_gpu": 0, "num_predict": n})
    return r["message"]["content"].strip()

def chercher(q, k=5):
    dense = np.argsort(-(V @ bge.encode(q, normalize_embeddings=True)))[:20]
    lex = np.argsort(-bm25.get_scores(tok(q)))[:20]
    cand = set(map(int, dense)) | set(map(int, lex))
    if images:
        top = {images[i] for i in np.argsort(-(I @ clip.encode(q, normalize_embeddings=True)))[:3]}
        cand |= {i for i, c in enumerate(chunks) if c["type"] == "figure" and c["image"] in top}
    cand = [i for i in cand if chunks[i]["texte"].strip()]
    scores = reranker.predict([(q, chunks[i]["titre"] + "\n" + chunks[i]["texte"]) for i in cand])
    return [dict(chunks[cand[j]], score=float(scores[j]), id=cand[j]) for j in np.argsort(-scores)[:k]]

class Etat(TypedDict, total=False):
    question: str
    requetes: list
    sources: list
    initiales: list
    essais: int
    ok: bool
    reponse: str
    etapes: list

def noter(e, texte):
    return e.get("etapes", []) + [texte]

def contexte(src):
    taille = 1200 if len(src) <= 3 else 800
    return "\n\n".join(f"[{i}] {c['titre']} | page {c['page']+1} | enquête {c['methode']}\n{c['texte'][:taille]}"
                       for i, c in enumerate(src, 1))

def analyser(e):
    r = tc.sous_requetes(e["question"])
    return {"requetes": r, "essais": 0, "etapes": noter(e, f"Analyse : {len(r)} requête(s)")}

def rechercher(e):
    r = e["requetes"]
    listes = [chercher(q, 3 if len(r) == 1 else 2) for q in r]
    uniques = {c["id"]: c for liste in listes for c in liste}
    src = list(uniques.values())[:6]
    return {"sources": src, "initiales": e.get("initiales") or src, "etapes": noter(e, f"Recherche : {len(src)} passages ({' | '.join(r)})")}

def juger(e):
    brut = llm(
        "Tu vérifies si des extraits permettent de répondre à une question. "
        "Si un extrait contient l'information demandée, même parmi d'autres chiffres, c'est suffisant.\n"
        f"Question : {e['question']}\n\nExtraits :\n{contexte(e['sources'])}\n\n"
        'Réponds en JSON : {"suffisant": true ou false, "manque": "information absente", '
        '"requete": "mots-clés pour chercher ce qui manque, sinon vide"}', json_=True, n=150)
    try:
        v = json.loads(brut)
    except json.JSONDecodeError:
        v = {}
    ok = str(v.get("suffisant", "")).lower() in ("true", "oui")
    sortie = {"ok": ok, "etapes": noter(e, "Jugement : suffisant" if ok else
                                        f"Jugement : insuffisant ({v.get('manque', 'non précisé')})")}
    if not ok and e["essais"] < MAX_REFORMULATIONS:
        nouvelle = str(v.get("requete") or "").strip()
        secours = [e["question"] + " marché du travail Maroc HCP", "indicateurs " + e["question"]]
        sortie["requetes"] = [nouvelle if nouvelle and nouvelle not in e["requetes"] else secours[e["essais"]]]
        sortie["essais"] = e["essais"] + 1
    return sortie

def suite(e):
    if e["ok"]:
        return "rediger"
    # nouvelle tentative seulement si le jugement vient d'en préparer une
    return "rechercher" if e["etapes"][-1].startswith("Jugement") and e["essais"] > \
        sum(x.startswith("Recherche") for x in e["etapes"]) - 1 else "replier"

def replier(e):
    # le juge (3B) rejette parfois de bons extraits : la génération décide, et peut encore refuser
    return {"sources": e["initiales"], "etapes": noter(e, "Repli sur les sources de la première recherche")}

def rediger(e):
    src = e["sources"]
    rep = llm(f"Extraits :\n{contexte(src)}\n\nQuestion : {e['question']}\n"
              "Réponds en français, brièvement, uniquement à partir des extraits. "
              "Après chaque chiffre, cite le numéro de l'extrait, par exemple [1]. "
              "Ne mélange pas des périodes différentes sans le dire. Dans « de X à Y », Y est la valeur la plus récente. "
              f"Si les extraits ne contiennent pas la réponse, écris : {REFUS}")
    if REFUS.rstrip(".") in rep:
        return {"reponse": REFUS, "etapes": noter(e, "Génération : refus")}
    cites = {int(n) for n in re.findall(r"\[(\d+)\]", rep)}
    valides = [src[n - 1] for n in sorted(cites) if 0 < n <= len(src)]
    alertes = []
    if not valides or len(valides) < len(cites):
        alertes.append("Attention : citation absente ou inexistante.")
    nombres = lambda t: {x.replace(".", ",") for x in re.findall(r"\d+(?:[.,]\d+)?", t)}
    base = " ".join(c["titre"] + " " + c["texte"] for c in (valides or src))
    absents = nombres(re.sub(r"\[\d+\]", "", rep)) - nombres(base + " " + e["question"])
    if absents:
        alertes.append("Attention, chiffres absents des sources citées : " + " ; ".join(sorted(absents)))
    alertes.append(tc.controler(valides or src))
    alertes += [tc.valeur_anterieure(e["question"], rep, e["sources"]), tc.rupture(e["question"])]
    rep = "\n\n".join([rep] + [a for a in alertes if a])
    return {"reponse": rep, "etapes": noter(e, "Génération et vérifications")}

g = StateGraph(Etat)
for f in (analyser, rechercher, juger, replier, rediger):
    g.add_node(f.__name__, f)
g.add_edge(START, "analyser"); g.add_edge("analyser", "rechercher"); g.add_edge("rechercher", "juger")
g.add_conditional_edges("juger", suite, ["rediger", "rechercher", "replier"])
g.add_edge("rediger", END); g.add_edge("replier", "rediger")
agent = g.compile()
