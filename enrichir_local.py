import json, os, ollama, pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = os.path.abspath("tessdata")
VISION = int(os.getenv("VISION", "0"))
F = "data/chunks.json"
chunks = json.load(open(F, encoding="utf-8"))

def a_faire(t):
    return [c for c in chunks if c["type"] == t and c["image"] and not c.get("enrichi")]

for c in a_faire("ocr") + a_faire("figure")[:VISION]:
    img = c["image"].replace("\\", "/")
    if c["type"] == "ocr":
        c["texte"] = " ".join(pytesseract.image_to_string(Image.open(img), lang="fra+ara").split())
    else:
        r = ollama.chat(model="qwen2.5vl:3b",
            messages=[{"role": "user", "images": [img], "content":
              "Decris en francais les graphiques de cette page : titre, periode, unite, valeurs lisibles. N'invente aucun chiffre."}],
            options={"temperature": 0, "num_gpu": 0, "num_ctx": 4096, "num_predict": 500, "repeat_penalty": 1.2})
        d = r["message"]["content"]
        c["texte"] = c["texte"][:600] + "\nDescription automatique : " + d
        print(img, "\n", d, "\n")
    c["enrichi"] = True
    print("fait :", c["type"], img, len(c["texte"]), "caracteres")
    json.dump(chunks, open(F, "w", encoding="utf-8"), ensure_ascii=False)
