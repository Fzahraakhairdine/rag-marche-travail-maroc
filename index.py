import json, numpy as np
from PIL import Image
from sentence_transformers import SentenceTransformer
from config import EMB_DEVICE

chunks = json.load(open("data/chunks.json", encoding="utf-8"))
bge = SentenceTransformer("BAAI/bge-m3", device=EMB_DEVICE)
bge.max_seq_length = 1024
np.save("data/texte.npy", bge.encode([f"{c['titre']}\n{c['texte']}" for c in chunks],
        normalize_embeddings=True, batch_size=8, show_progress_bar=True))
images = sorted({c["image"] for c in chunks if c["image"]})
if images:
    clip = SentenceTransformer("clip-ViT-B-32", device=EMB_DEVICE)
    np.save("data/images.npy", clip.encode([Image.open(p) for p in images],
            normalize_embeddings=True, batch_size=16))
json.dump(images, open("data/images.json", "w"))
