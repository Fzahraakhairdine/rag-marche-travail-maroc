import json, time, fitz, pandas as pd, streamlit as st
from rag import agent, reranker

st.set_page_config(page_title="Assistant emploi Maroc", page_icon="📊", layout="wide")

ETAPES = {"analyser": "Analyse de la question", "rechercher": "Recherche hybride et reclassement",
          "juger": "Contrôle des sources", "reformuler": "Reformulation",
          "rediger": "Génération et vérifications", "refuser": "Refus"}
SUGGESTIONS = ["Quel est le taux de chômage strict au troisième trimestre 2026 ?",
               "Quel est le taux de chômage strict des femmes au troisième trimestre 2026 ?",
               "Quel était le taux de chômage en 2020 ?",
               "Quel est le taux de chômage en France en 2026 ?"]

@st.cache_data
def corpus():
    docs = json.load(open("data/docs.json", encoding="utf-8"))
    chunks = pd.DataFrame(json.load(open("data/chunks.json", encoding="utf-8")))
    table = pd.DataFrame([{"Document": d["titre"], "Pages": len(fitz.open(f"data/pdf/{i}.pdf")),
                           "Passages": int((chunks.doc == i).sum()), "Lien": d["url"]}
                          for i, d in docs.items()])
    return table, chunks

@st.cache_data
def image_page(doc, page, bbox):
    p = fitz.open(f"data/pdf/{doc}.pdf")[page]
    p.draw_rect(fitz.Rect(bbox), color=(1, 0.6, 0), fill=(1, 0.9, 0), fill_opacity=0.25)
    return p.get_pixmap(dpi=130).tobytes("png")

# en mode rapide, le nœud « juger » accepte tout : on ne l'affiche pas
RAPIDE = "MODE RAPIDE" in open("rag.py", encoding="utf-8").read()

def repondre(question):
    etat, etapes, debut = {"question": question}, [], time.time()
    with st.status("Traitement en cours...", expanded=True) as statut:
        for maj in agent.stream({"question": question}, stream_mode="updates"):
            for noeud, valeurs in maj.items():
                etat.update(valeurs or {})
                if noeud == "juger" and RAPIDE:
                    continue
                etapes.append(f"{ETAPES.get(noeud, noeud)} ({time.time() - debut:.0f} s)")
                st.write(etapes[-1])
        statut.update(label="Terminé", state="complete", expanded=False)
    src = etat.get("sources", [])
    scores = reranker.predict([(question, c["titre"] + "\n" + c["texte"]) for c in src]) if src else []
    return {"question": question, "reponse": etat["reponse"], "sources": src,
            "scores": [float(x) for x in scores], "etapes": etapes, "duree": time.time() - debut}

hist = st.session_state.setdefault("hist", [])

with st.sidebar:
    st.header("Questions suggérées")
    choix = None
    for s in SUGGESTIONS:
        if st.button(s):
            choix = s
    st.divider()
    if hist:
        export = "\n\n".join(f"Question : {h['question']}\nRéponse : {h['reponse']}\nSources : " +
                             " ; ".join(f"[{i}] {c['titre']} p.{c['page']+1}" for i, c in enumerate(h["sources"], 1))
                             for h in hist)
        st.download_button("Exporter la conversation", export, "conversation.txt")
        if st.button("Effacer l'historique"):
            hist.clear()
            st.rerun()
    st.caption("Chaque question est traitée indépendamment des précédentes.")

st.title("Marché du travail au Maroc")
st.caption("Réponses à partir des publications du HCP, avec sources vérifiables")
chat, tableau = st.tabs(["Assistant", "Corpus"])

with tableau:
    table, chunks = corpus()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", len(table))
    c2.metric("Pages", int(table.Pages.sum()))
    c3.metric("Passages", len(chunks))
    c4.metric("Pages lues par OCR", int(((chunks.type == "ocr") & (chunks.texte.str.len() > 20)).sum()))
    g, d = st.columns(2)
    g.subheader("Passages par type")
    g.bar_chart(chunks.type.value_counts())
    d.subheader("Passages par enquête")
    d.bar_chart(chunks.methode.value_counts())
    st.dataframe(table, hide_index=True, column_config={"Lien": st.column_config.LinkColumn()})

question = st.chat_input("Posez votre question sur l'emploi au Maroc") or choix

with chat:
    gauche, droite = st.columns([1, 1])
    with gauche:
        for h in hist:
            st.chat_message("user").write(h["question"])
            with st.chat_message("assistant"):
                st.markdown(h["reponse"])
                st.caption(f"Temps : {h['duree']:.0f} s")
        if question:
            st.chat_message("user").write(question)
            try:
                hist.append(repondre(question))
                st.rerun()
            except Exception as e:
                st.error(f"Le traitement a échoué. Vérifiez qu'Ollama est ouvert. Détail : {e}")
    with droite:
        if not hist:
            st.info("Les sources de la dernière réponse s'afficheront ici.")
        elif hist[-1]["sources"]:
            h = hist[-1]
            src = h["sources"]
            st.subheader("Sources récupérées")
            i = st.radio("Choisir une source", range(len(src)), key=f"src{len(hist)}",
                         format_func=lambda i: f"[{i+1}] {src[i]['titre'][:55]} (p. {src[i]['page']+1})")
            c = src[i]
            a, b, e = st.columns(3)
            a.metric("Type", c["type"])
            b.metric("Enquête", c["methode"])
            e.metric("Score de reclassement", f"{h['scores'][i]:.2f}")
            with st.expander("Passage récupéré"):
                st.write(c["texte"])
            st.image(image_page(c["doc"], c["page"], tuple(c["bbox"])), width="stretch")
            with st.expander("Étapes exécutées"):
                for etape in h["etapes"]:
                    st.write(etape)
