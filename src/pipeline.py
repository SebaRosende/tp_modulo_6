"""Ejecutor secuencial del flujo (mismo ruteo que el grafo de LangGraph). Sirve como respaldo si langgraph no está."""
from src import nodes
from src import database

def estado_inicial(paciente_id, datos, usar_llm=False, extra=None, correcciones=None):
    return {"paciente_id": paciente_id, "datos": datos, "usar_llm": usar_llm, "extra": extra or {},
            "correcciones": correcciones or []}

def registrar(s):
    """Guarda la ficha y el resultado de una consulta; devuelve su ID persistente."""
    return database.save_consultation(s)

def run(paciente_id, datos, usar_llm=False, log=True, extra=None, correcciones=None):
    s = estado_inicial(paciente_id, datos, usar_llm, extra, correcciones)
    s.update(nodes.validar(s))
    if s["ruta"] == "predecir":
        for paso in (nodes.predecir, nodes.recuperar):
            s.update(paso(s))
        if nodes.usar_agente(s):
            s.update(nodes.revisar_evidencia(s))
        for paso in (nodes.resumir, nodes.verificar):
            s.update(paso(s))
    if log:
        s["consulta_id"] = registrar(s)
    return s
