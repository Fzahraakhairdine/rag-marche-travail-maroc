# Assistant RAG : marché du travail au Maroc (sources HCP)

Questions-réponses sur les publications du HCP, avec sources surlignées.
PFA, 5e année IA & Science des Données, EMSI Rabat, 2026/2027.

## Architecture
PyMuPDF et Tesseract, BGE-M3 + BM25 + CLIP, cross-encoder mmarco-mMiniLMv2,
qwen2.5:3b (Ollama, CPU), LangGraph, Streamlit.

## Lancement (Windows, Python 3.11)
    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt
    ollama pull qwen2.5:3b
    .\.venv\Scripts\python -m streamlit run app.py

Les données et l'index sont fournis. Les modèles d'embeddings sont téléchargés au premier lancement.

## Résultats (26 questions)
23 réponses correctes, dont 8 refus hors corpus sur 8. Citations correctes : 11 sur 18.
Détails dans notebook_rag_hcp_final.ipynb.

## Limites
Application non agentique (version expérimentale : rag_agentique.py),
images non lues par le modèle générateur, extraction des courbes imparfaite,
tableaux non évalués.
