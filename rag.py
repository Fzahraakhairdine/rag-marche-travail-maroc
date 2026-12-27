"""Pipeline RAG de l'application : recherche hybride, reclassement, génération et contrôles."""
import json, os, re
from typing import TypedDict

import numpy as np, ollama
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from langgraph.graph import StateGraph, START, END

import temporal_consistency as tc
from config import LLM, EMB_DEVICE

REFUS = "Je ne trouve pas cette information dans le corpus."

# ---------- Index ----------
def tok(texte):
    """Mots et nombres ; les décimaux restent entiers (12,5)."""
    return [t.replace(".", ",") for t in re.findall(r"\d+(?:[.,]\d+)?|\w+", texte.lower())]

chunks = json.load(open("data/chunks.json", encoding="utf-8"))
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

# ---------- Recherche ----------
def chercher(q, k=3):
    """Union dense + BM25 + images, puis reclassement par cross-encoder."""
    dense = np.argsort(-(V @ bge.encode(q, normalize_embeddings=True)))[:20]
    lex = np.argsort(-bm25.get_scores(tok(q)))[:20]
    cand = set(map(int, dense)) | set(map(int, lex))
    if images:
        top = {images[i] for i in np.argsort(-(I @ clip.encode(q, normalize_embeddings=True)))[:3]}
        cand |= {i for i, c in enumerate(chunks) if c["type"] in ("figure", "ocr") and c["image"] in top}
    cand = list(cand)
    scores = reranker.predict([(q, chunks[i]["titre"] + "\n" + chunks[i]["texte"]) for i in cand])
    return [chunks[cand[j]] for j in np.argsort(-scores)[:k]]

# ---------- Génération ----------
def llm(prompt):
    r = ollama.chat(model=LLM, messages=[{"role": "user", "content": prompt}],
                    options={"temperature": 0, "num_predict": 200, "num_ctx": 4096, "num_gpu": 0})
    return r["message"]["content"].strip()

def contexte(sources):
    return "\n\n".join(f"[{i}] {c['titre']} | page {c['page']+1} | enquête {c['methode']}\n{c['texte'][:1200]}"
                       for i, c in enumerate(sources, 1))

def nombres(texte):
    return {n.replace(".", ",") for n in re.findall(r"\d+(?:[.,]\d+)?", texte)}

def controles(question, reponse, sources, ctx):
    """Liste des avertissements à ajouter à la réponse."""
    alertes = []
    absents = nombres(re.sub(r"\[\d+\]", "", reponse)) - nombres(ctx + " " + question)
    if absents:
        alertes.append("Attention, chiffres absents des sources : " + " ; ".join(absents))
    if REFUS.rstrip(".") not in reponse:
        if {"ENE", "EMO"} <= {c["methode"] for c in sources}:
            alertes.append("Attention : sources ENE et EMO, résultats non directement comparables.")
        alertes += [a for a in (tc.valeur_anterieure(question, reponse, sources), tc.rupture(question)) if a]
    return alertes

# ---------- Graphe ----------
class Etat(TypedDict, total=False):
    question: str
    sources: list
    reponse: str

def rechercher(etat):
    return {"sources": chercher(etat["question"])}

def rediger(etat):
    question, sources = etat["question"], etat["sources"]
    ctx = contexte(sources)
    reponse = llm(f"Extraits :\n{ctx}\n\nQuestion : {question}\n"
                  "Reponds en une ou deux phrases en francais avec le chiffre exact des extraits "
                  "et le numero de la source, par exemple [1]. "
                  f"Si les extraits ne contiennent pas la reponse, ecris : {REFUS}")
    return {"reponse": "\n\n".join([reponse] + controles(question, reponse, sources, ctx))}

g = StateGraph(Etat)
g.add_node("rechercher", rechercher)
g.add_node("rediger", rediger)
g.add_edge(START, "rechercher")
g.add_edge("rechercher", "rediger")
g.add_edge("rediger", END)
agent = g.compile()
