"""Agente de revisión de evidencia con un LLM simulado (sin llamadas externas): decisiones, controles y alternativa
sin agente. Ejecutar: python -m tests.test_agente"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage

from src import agente, database, graph, llm, nodes, pipeline, skills

_BASE = {}


def setup_module(module=None):
    """Base SQLite temporal para todo el módulo (pytest la llama sola; con `python -m` la llama el bloque final)."""
    _BASE["dir"] = TemporaryDirectory(ignore_cleanup_errors=True)
    _BASE["patch"] = patch.object(database, "DB_PATH", Path(_BASE["dir"].name) / "test.sqlite3")
    _BASE["patch"].start()
    nodes.reset_retriever()


def teardown_module(module=None):
    nodes.reset_retriever()
    _BASE.pop("patch").stop()
    _BASE.pop("dir").cleanup()


DATOS_P007 = {"edad": 70, "sexo": "M", "temperatura": 38.7, "spo2": 91, "fr": 26, "fc": 108,
              "tos_productiva": True, "disnea": True, "dolor_pleuritico": True, "epoc": False}


def _llamada(nombre, args=None, i=1):
    return AIMessage(content="", tool_calls=[{"name": nombre, "args": args or {}, "id": f"c{i}"}])


def _decision(*decisiones, i=2):
    return _llamada("registrar_decision",
                    {"decisiones": [{"nota_id": n, "pertinente": p, "motivo": m} for n, p, m in decisiones]}, i)


class LLMSimulado:
    """Devuelve las respuestas en orden y guarda los mensajes que recibió y las tools que se le enlazaron."""

    def __init__(self, respuestas):
        self.respuestas, self.recibidos, self.tools = list(respuestas), [], []

    def __call__(self, tools):   # reemplaza a llm.chat_con_tools
        self.tools = [t.name for t in tools]
        return self

    def invoke(self, msgs):
        self.recibidos.append(list(msgs))
        if not self.respuestas:
            raise AssertionError("el agente pidió más pasos de los previstos")
        r = self.respuestas.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _con_llm(simulado):
    return (patch.object(llm, "chat_con_tools", simulado), patch.object(llm, "disponible", return_value=True),
            patch.object(llm, "modelo_nombre", return_value="simulado"))


def _revisar(paciente_id, respuestas):
    sim = LLMSimulado(respuestas)
    a, b, c = _con_llm(sim)
    with a, b, c:
        return agente.revisar(paciente_id), sim


def _rechaza(paciente_id, respuestas, texto):
    try:
        _revisar(paciente_id, respuestas)
    except agente.AgenteError as exc:
        assert texto in str(exc), str(exc)
        return exc
    raise AssertionError(f"se esperaba AgenteError: {texto}")


def test_skill_define_tools_y_tope():
    skill = skills.cargar(agente.SKILL)
    assert skill.meta["primer_paso"] == "buscar_antecedentes_neumonia"
    assert skill.meta["tools"].split(" | ") == ["obtener_historia_clinica", "registrar_decision"]
    assert int(skill.meta["max_pasos"]) == 4
    assert "se descarta neumonía" in skill.instrucciones and "NAC" in skill.instrucciones


def test_acepta_sin_consultar_la_historia():
    r, sim = _revisar("P001", [_decision(("N002", True, "Neumonía con infiltrado tratada con antibiótico"), i=1)])
    assert sim.tools == ["obtener_historia_clinica", "registrar_decision"]   # solo las que lista la skill
    # La conversación arranca con el primer paso fijo: la búsqueda y su resultado.
    primero = sim.recibidos[0]
    assert primero[2].tool_calls[0]["name"] == "buscar_antecedentes_neumonia"
    assert isinstance(primero[3], ToolMessage) and "N002" in primero[3].content
    assert r["decidio"] and r["pasos"] == 1 and r["busqueda"] == ["N002"]
    assert [p["nota_id"] for p in r["pertinentes"]] == ["N002"] and r["descartadas"] == []
    assert [t["tool"] for t in r["traza"]] == ["buscar_antecedentes_neumonia", "registrar_decision"]


def test_descarta_consulta_la_historia_y_agrega():
    r, sim = _revisar("P007", [
        _llamada("obtener_historia_clinica", i=1),
        _decision(("N022", True, "Internación por neumonía"), ("N023", False, "Rx sin infiltrados: se descarta neumonía"),
                  ("N020", True, "Diagnóstico de NAC con consolidación")),
    ])
    assert r["busqueda"] == ["N022", "N023"]
    assert [(p["nota_id"], p["origen"]) for p in r["pertinentes"]] == [("N022", "búsqueda"), ("N020", "historia")]
    assert [d["nota_id"] for d in r["descartadas"]] == ["N023"]
    assert [t["tool"] for t in r["traza"]] == ["buscar_antecedentes_neumonia", "obtener_historia_clinica", "registrar_decision"]
    historia = sim.recibidos[1][-1]   # el resultado de la historia completa vuelve al LLM
    assert isinstance(historia, ToolMessage) and "N020" in historia.content and "Héctor Gómez" in historia.content


def test_rechaza_notas_que_no_vio():
    # N020 existe y es de P007, pero el agente no consultó la historia: no pudo haberla visto.
    _rechaza("P007", [_decision(("N020", True, "NAC"), i=1)], "no vio: N020")
    # Una nota de otro paciente tampoco.
    _rechaza("P007", [_llamada("obtener_historia_clinica", i=1), _decision(("N002", True, "neumonía"))], "no vio: N002")


def test_descarte_sin_motivo_no_se_aplica():
    r, _ = _revisar("P007", [_decision(("N022", True, "Neumonía"), ("N023", False, ""), i=1)])
    assert [p["nota_id"] for p in r["pertinentes"]] == ["N022", "N023"] and r["descartadas"] == []
    # Una nota recuperada sin decisión también se mantiene.
    r, _ = _revisar("P007", [_decision(("N022", True, "Neumonía"), i=1)])
    assert [p["nota_id"] for p in r["pertinentes"]] == ["N022", "N023"]


def test_tope_de_pasos_y_tools_inexistentes():
    exc = _rechaza("P007", [_llamada("obtener_historia_clinica", i=k) for k in range(1, 5)], "tope de 4 pasos")
    assert len(exc.traza) == 5   # paso 0 fijo + 4 del LLM
    r, sim = _revisar("P001", [_llamada("buscar_en_historial", {"consulta": "neumonía"}, i=1),
                               _decision(("N002", True, "Neumonía"), i=2)])
    assert "no está disponible" in sim.recibidos[1][-1].content and r["decidio"]


def _flujo(respuestas, usar_llm=True, ejecutor=pipeline.run):
    sim = LLMSimulado(respuestas)
    a, b, c = _con_llm(sim)
    with a, b, c:
        return ejecutor("P007", DATOS_P007, usar_llm=usar_llm, log=False), sim


def test_nodo_en_el_flujo_y_alternativa():
    respuestas = lambda: [_llamada("obtener_historia_clinica", i=1),
                          _decision(("N022", True, "Neumonía"), ("N023", False, "Se descarta neumonía"),
                                    ("N020", True, "NAC"))]
    for ejecutor in (pipeline.run, graph.run):   # el grafo de LangGraph y el ejecutor secuencial rutean igual
        with patch.object(llm, "invocar", side_effect=RuntimeError("sin red")):   # el resumen cae a la plantilla
            s, _ = _flujo(respuestas(), ejecutor=ejecutor)
        assert [n["nota_id"] for n in s["notas"]] == ["N022", "N020"], ejecutor
        assert "N023" in {n["nota_id"] for n in s["notas_descartadas"]}
        assert s["verificacion"]["ok"] and "[N020]" in s["respuesta"] and "[N023]" not in s["respuesta"]
        # El verificador rechaza una cita a la nota que descartó el agente.
        mal = nodes.verificar({**s, "resumen": s["respuesta"] + " [N023]", "generador": "plantilla"})
        assert not mal["verificacion"]["sin_citas_a_notas_descartadas"]

    # Sin LLM el agente no corre: el resumen usa la búsqueda léxica.
    with patch.object(agente, "revisar", side_effect=AssertionError("no debía correr")):
        s = pipeline.run("P007", DATOS_P007, usar_llm=False, log=False)
    assert [n["nota_id"] for n in s["notas"]] == ["N022", "N023"] and "agente" not in s["rag"]

    # Si el LLM falla, el flujo sigue con la búsqueda léxica y queda registrado.
    with patch.object(llm, "invocar", side_effect=RuntimeError("sin red")):
        s, _ = _flujo([RuntimeError("servicio caído")], usar_llm=True)
    assert [n["nota_id"] for n in s["notas"]] == ["N022", "N023"]
    assert s["rag"]["agente"]["decidio"] is False and "servicio caído" in s["rag"]["agente"]["error"]


if __name__ == "__main__":
    setup_module()
    try:
        test_skill_define_tools_y_tope()
        test_acepta_sin_consultar_la_historia()
        test_descarta_consulta_la_historia_y_agrega()
        test_rechaza_notas_que_no_vio()
        test_descarte_sin_motivo_no_se_aplica()
        test_tope_de_pasos_y_tools_inexistentes()
        test_nodo_en_el_flujo_y_alternativa()
    finally:
        teardown_module()
    print("tests del agente OK")
