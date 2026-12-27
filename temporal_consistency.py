"""Cohérence temporelle : rupture ENE/EMO et confusion entre trimestres."""
import re

AVERTISSEMENT = ("Attention : les sources mêlent les enquêtes ENE et EMO. "
                 "Leurs résultats ne sont pas directement comparables.")
RUPTURE = ("Attention : la comparaison demandée traverse le passage de l'enquête ENE à l'enquête EMO. "
           "Utiliser les séries rétropolées ou éviter de comparer directement.")
ANTERIEURE = ("Attention : un chiffre cité semble être la valeur de la période précédente. "
              "Vérifiez la source.")
TRIMESTRE = r"(premier|deuxième|troisième|quatrième) trimestre(?: de)? (20\d\d)"

def annees(question):
    return sorted(set(re.findall(r"\b20[0-3]\d\b", question)))

def sous_requetes(question):
    a = annees(question)
    if len(a) < 2:
        return [question]
    base = re.sub(r"\b20[0-3]\d\b", "", question)
    return [f"{base} {x}" for x in a] + [f"séries rétropolées méthodologie EMO {question}"]

def controler(sources_citees):
    methodes = {c["methode"] for c in sources_citees}
    return AVERTISSEMENT if {"ENE", "EMO"} <= methodes else ""

def rupture(question):
    a = annees(question)
    return RUPTURE if len(a) > 1 and a[0] < "2026" <= a[-1] else ""

def valeur_anterieure(question, reponse, sources):
    """Signale la valeur de départ d'un « de X % à Y % » donnée pour la période du document."""
    voulu = re.search(TRIMESTRE, question.lower())
    if not voulu:
        return ""
    cites = set(re.findall(r"\d+,\d+", reponse.replace(".", ",")))
    for c in sources:
        titre = re.search(TRIMESTRE, c["titre"].lower())
        if not titre or titre.groups() != voulu.groups():
            continue
        for avant, apres in re.findall(r"de\s+(\d+,\d+)\s*%\s+à\s+(\d+,\d+)\s*%", c["texte"]):
            if avant in cites and apres not in cites:
                return ANTERIEURE
    return ""
