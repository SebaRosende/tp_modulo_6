"""Grafo de LangGraph: validar -> (pedir_datos | predecir -> recuperar -> [revisar_evidencia] -> resumir -> verificar).
El nodo revisar_evidencia (agente) corre solo si se usa el LLM."""
from langgraph.graph import END, START, StateGraph
from src import nodes
from src.pipeline import estado_inicial, registrar

_GRAFO = None

def build_graph():
    g = StateGraph(nodes.Estado)
    for nombre, fn in [("validar", nodes.validar), ("predecir", nodes.predecir), ("recuperar", nodes.recuperar),
                       ("revisar_evidencia", nodes.revisar_evidencia),
                       ("resumir", nodes.resumir), ("verificar", nodes.verificar)]:
        g.add_node(nombre, fn)
    g.add_edge(START, "validar")
    g.add_conditional_edges("validar", lambda s: s["ruta"], {"pedir_datos": END, "predecir": "predecir"})
    g.add_edge("predecir", "recuperar")
    g.add_conditional_edges("recuperar", lambda s: "revisar_evidencia" if nodes.usar_agente(s) else "resumir",
                            {"revisar_evidencia": "revisar_evidencia", "resumir": "resumir"})
    g.add_edge("revisar_evidencia", "resumir")
    g.add_edge("resumir", "verificar"); g.add_edge("verificar", END)
    return g.compile()

def run(paciente_id, datos, usar_llm=False, log=True, extra=None, correcciones=None):
    global _GRAFO
    _GRAFO = _GRAFO or build_graph()
    s = _GRAFO.invoke(estado_inicial(paciente_id, datos, usar_llm, extra, correcciones))
    if log:
        s["consulta_id"] = registrar(s)
    return s
