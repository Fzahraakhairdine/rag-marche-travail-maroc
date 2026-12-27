import json, re, time, pathlib, requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

BASE = "https://www.hcp.ma/"
LISTES = ["Actualite-marche-du-travail_r424.html", "Publications-Marche-du-travail_r425.html"]
s = requests.Session()
s.headers["User-Agent"] = "PFA-EMSI (projet etudiant)"
out = pathlib.Path("data/pdf"); out.mkdir(parents=True, exist_ok=True)

def soup(url):
    time.sleep(1.5)
    r = s.get(url, timeout=60); r.raise_for_status()
    return BeautifulSoup(r.content, "html.parser")

articles = set()
for liste in LISTES:
    for start in range(0, 60, 10):  # pagination
        for a in soup(f"{BASE}{liste}?start={start}").select("a[href]"):
            if re.search(r"_a\d+\.html", a["href"]):
                articles.add(urljoin(BASE, a["href"]).split("?")[0].split("#")[0])

docs = {}
for url in sorted(articles):
    try:
        page = soup(url)
        titre = page.title.get_text(strip=True)
        if not re.search(r"travail|emploi|ch[oô]mage|activit", titre, re.I):
            continue
        for a in page.select('a[href*="/attachment/"], a[href*="/file/"]'):
            lien, nom = urljoin(BASE, a["href"]), a.get_text(strip=True)
            if re.search(r"_ar\b|_ar\.|\(ar", nom, re.I):  # versions arabes exclues
                continue
            ident = re.search(r"/(?:attachment|file)/(\d+)", lien)
            if not ident or ident[1] in docs:
                continue
            r = s.get(lien, timeout=120); time.sleep(1.5)
            if r.content[:4] != b"%PDF":
                continue
            (out / f"{ident[1]}.pdf").write_bytes(r.content)
            docs[ident[1]] = {"titre": titre, "url": url, "pdf": lien}
            print(len(docs), titre)
    except requests.RequestException as e:
        print("ignoré", url, e)
pathlib.Path("data/docs.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")
