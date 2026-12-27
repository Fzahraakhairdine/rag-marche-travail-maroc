import json, shutil, numpy as np
from sentence_transformers import SentenceTransformer

chunks = json.load(open("data/chunks.json", encoding="utf-8"))
V = np.load("data/texte.npy")
assert len(V) == len(chunks), "index et passages desalignes"
idx = [i for i, c in enumerate(chunks) if c.get("enrichi")]
shutil.copy("data/texte.npy", "data/texte_avant.npy")
bge = SentenceTransformer("BAAI/bge-m3", device="cpu")
bge.max_seq_length = 1024
V[idx] = bge.encode([chunks[i]["titre"] + "\n" + chunks[i]["texte"] for i in idx],
                    normalize_embeddings=True, batch_size=8, show_progress_bar=True)
np.save("data/texte.npy", V)
print(len(idx), "passages mis a jour")
