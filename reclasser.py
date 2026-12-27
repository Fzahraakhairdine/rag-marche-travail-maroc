import json, re, pathlib
p = pathlib.Path("data/chunks.json")
chunks = json.loads(p.read_text(encoding="utf-8"))
for c in chunks:
    t = c["titre"]
    if re.search("EMO|main.d.(\u0153|oe)uvre", t):
        c["methode"] = "EMO"
    elif re.search("20[01][0-9]|202[0-5]|nationale sur l.emploi", t):
        c["methode"] = "ENE"
    else:
        c["methode"] = "inconnue"
p.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
for m in ("ENE", "EMO", "inconnue"):
    print(m, sum(c["methode"] == m for c in chunks))
