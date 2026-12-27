# Assistant RAG multimodal : marché du travail au Maroc

## Lancement
Installer Python 3.10+, Ollama, et PyTorch avec CUDA (voir pytorch.org), puis :

    pip install -r requirements.txt
    ollama pul
    l qwen2.5:7b
    ollama pull qwen2.5vl:7b
    python scrape.py
    python ingest.py      # long : le modèle de vision lit les figures
    python index.py
    streamlit run app.py
    python evaluer.py     # après avoir créé questions.csv

## Planning sur 3 jours
- Jour 1 : installation, collecte, ingestion (la laisser tourner), contrôle manuel des PDF et tableaux.
- Jour 2 : tests du chatbot, corrections, 30 questions annotées (dont 8 hors corpus).
- Jour 3 : évaluation, notebook, article, démonstration.

## Limites à mentionner
Tableaux parfois mal détectés, figures décrites par un modèle (chiffres à vérifier),
surlignage au niveau du bloc (page entière pour les figures), détection ENE/EMO par mots-clés.
