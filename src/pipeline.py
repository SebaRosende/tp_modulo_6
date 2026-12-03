"""Ejecutor secuencial del flujo (mismo ruteo que el grafo de LangGraph). Sirve como respaldo si langgraph no está."""
import json, datetime
from src import nodes
from src.config import RUNS

def estado_inicial(paciente_id, datos, usar_llm=False, extra=None, correcciones=None):
    return {"paciente_id": paciente_id, "datos": datos, "usar_llm": usar_llm, "extra": extra or {},
            "correcciones": correcciones or []}

def registrar(s):
    """Persistencia simple: bitácora JSONL de consultas (auditoría)."""
    RUNS.mkdir(exist_ok=True)
    with open(RUNS / "consultas.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": datetime.datetime.now().isoformat(timespec="seconds"), "paciente_id": s["paciente_id"],
                            "ruta": s["ruta"], "probabilidad": s.get("probabilidad"),
                            "notas": [n["nota_id"] for n in s.get("notas", [])],
                            "correcciones": s.get("correcciones"), "verificacion": s.get("verificacion")},
                           ensure_ascii=False) + "\n")

def run(paciente_id, datos, usar_llm=False, log=True, extra=None, correcciones=None):
    s = estado_inicial(paciente_id, datos, usar_llm, extra, correcciones)
    s.update(nodes.validar(s))
    if s["ruta"] == "predecir":
        for paso in (nodes.predecir, nodes.recuperar, nodes.resumir, nodes.verificar):
            s.update(paso(s))
    if log:
        registrar(s)
    return s
