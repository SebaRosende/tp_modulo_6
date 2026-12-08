"""Gold set del retriever en dos partes:
- calibración: eval/retrieval_gold.json sobre los 6 pacientes de la app (con él se eligieron consulta y umbral); P007,
  armado después para mostrar las decisiones del agente, va en su propio split ("demo del agente");
- ciego: eval/retrieval_benchmark.json, pacientes y notas que solo existen en la base temporal de la evaluación.
Relevancia graduada (2 = episodio de neumonía, 1 = mención del antecedente); en las métricas binarias, relevante = 1 o 2."""
import json
import math
import sqlite3
from contextlib import closing

from src import database
from src.config import ROOT

EV = ROOT / "eval"


def gold():
    """[{paciente_id, split, relevancia: {nota_id: grado}, prueba}]"""
    out = []
    for g in json.loads((EV / "retrieval_gold.json").read_text(encoding="utf-8")):
        rel = g["relevantes"]
        rel = rel if isinstance(rel, dict) else {n: 2 for n in rel}
        out.append({"paciente_id": g["paciente_id"], "split": g.get("split", "calibración"), "relevancia": rel,
                    "prueba": g.get("prueba", "pacientes de la app (usados para calibrar consulta y umbral)")})
    for p in _ciego()["pacientes"]:
        out.append({"paciente_id": p["paciente_id"], "split": "ciego", "prueba": p["prueba"],
                    "relevancia": {n["nota_id"]: n["relevancia"] for n in p["notas"] if n.get("relevancia")}})
    return out


def _ciego():
    return json.loads((EV / "retrieval_benchmark.json").read_text(encoding="utf-8"))


def cargar_ciego():
    """Inserta los pacientes y notas del conjunto ciego en la base ACTUAL (usar solo con una base temporal)."""
    database.initialize()
    # `with sqlite3.connect(...)` confirma la transacción pero NO cierra la conexión; en Windows un archivo abierto no se
    # puede borrar, y la base temporal de los tests fallaba al limpiarse (PermissionError). `closing` la cierra.
    with closing(sqlite3.connect(database.DB_PATH)) as conn, conn:
        for p in _ciego()["pacientes"]:
            conn.execute("INSERT OR REPLACE INTO patients (paciente_id, nombre, sexo, edad) VALUES (?, ?, ?, ?)",
                         (p["paciente_id"], p["nombre"], p["sexo"], p["edad"]))
            conn.executemany(
                "INSERT OR REPLACE INTO clinical_notes (nota_id, paciente_id, fecha, tipo, texto) VALUES (?, ?, ?, ?, ?)",
                [(n["nota_id"], p["paciente_id"], n["fecha"], n["tipo"], n["texto"]) for n in p["notas"]])


def metricas_paciente(ids, relevancia, k):
    """Métricas de un paciente: ids = notas recuperadas en orden (top-k sobre el umbral)."""
    rel = {n for n, g in relevancia.items() if g > 0}
    hit = [i for i in ids if i in rel]
    dcg = sum((2 ** relevancia.get(i, 0) - 1) / math.log2(pos + 2) for pos, i in enumerate(ids[:k]))
    ideal = sorted(relevancia.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(pos + 2) for pos, g in enumerate(ideal) if g > 0)
    return {
        "recall": len(hit) / len(rel) if rel else None,
        "precision": len(hit) / len(ids) if ids else (1.0 if not rel else 0.0),
        "rr": next((1 / (pos + 1) for pos, i in enumerate(ids) if i in rel), 0.0) if rel else None,
        "ndcg": dcg / idcg if idcg else None,
        "correcto": set(ids) == rel,
        "falso_positivo": bool(ids) and not rel,
    }


def agregar(filas):
    """Promedios sobre las filas; recall, MRR y nDCG solo sobre pacientes con notas relevantes."""
    con = [f for f in filas if f["recall"] is not None]
    sin = [f for f in filas if f["recall"] is None]
    prom = lambda xs: sum(xs) / len(xs) if xs else None
    return {"pacientes": len(filas), "con_relevantes": len(con),
            "recall@k": prom([f["recall"] for f in con]), "MRR": prom([f["rr"] for f in con]),
            "nDCG@k": prom([f["ndcg"] for f in con]), "precision": prom([f["precision"] for f in filas]),
            "acierto_exacto": prom([f["correcto"] for f in filas]),
            "falsos_positivos": sum(f["falso_positivo"] for f in sin), "sin_relevantes": len(sin)}
