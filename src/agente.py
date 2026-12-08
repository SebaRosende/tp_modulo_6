"""Agente de revisión de evidencia: el único paso del flujo donde el LLM decide qué hacer.

Recibe lo que trajo la búsqueda léxica de antecedentes y decide, con la skill `revisar-evidencia-neumonia`:
- aceptar las notas recuperadas que son evidencia de neumonía;
- descartar las que solo comparten palabras con la neumonía (negaciones, otras enfermedades), con un motivo;
- consultar la historia completa (`obtener_historia_clinica`) para encontrar antecedentes escritos con otros términos.

La skill define las instrucciones, las tools que se le dan al LLM, el primer paso fijo y el tope de pasos. Controles:
- las tools de lectura están fijadas al paciente y no tienen argumentos: el agente no puede leer otro historial;
- solo puede decidir sobre notas que vio en la salida de una tool; si nombra otra, se rechaza la decisión entera;
- un descarte sin motivo no se aplica: la nota se mantiene;
- si el LLM falla, no termina dentro del tope de pasos o la decisión es inválida, el flujo sigue con la búsqueda léxica
  (lo resuelve el nodo `revisar_evidencia` de `src/nodes.py`)."""
import json

from src import herramientas, llm, skills

SKILL = "revisar-evidencia-neumonia"
VERDADERO = (True, "true", "True", "sí", "si", 1)


class AgenteError(RuntimeError):
    """El agente no llegó a una decisión válida. `traza` conserva los pasos que alcanzó a dar."""

    def __init__(self, mensaje, traza=None):
        super().__init__(mensaje)
        self.traza = traza or []


def _json(x):
    return json.dumps(x, ensure_ascii=False, default=str)


def _tools(skill, paciente_id):
    """Solo las tools que lista la skill. Las de lectura vienen fijadas al paciente."""
    lectura = {t.name: t for t in herramientas.tools_para(paciente_id)}
    nombres = [n.strip() for n in skill.meta["tools"].split("|") if n.strip()]
    return lectura, {n: herramientas.tool_registrar_decision() if n == "registrar_decision" else lectura[n]
                     for n in nombres}


def _validar(args, vistas, recuperadas, traza):
    """Convierte la llamada a `registrar_decision` en notas pertinentes y descartadas, o rechaza la decisión."""
    por_id = {}
    for d in (args or {}).get("decisiones") or []:
        nid = str(d.get("nota_id", "")).strip()
        if nid not in vistas:
            raise AgenteError(f"El agente decidió sobre una nota que no vio: {nid or '(vacía)'}.", traza)
        por_id[nid] = {"pertinente": d.get("pertinente") in VERDADERO, "motivo": str(d.get("motivo") or "").strip()}

    pertinentes, descartadas = [], []
    for nid in recuperadas:   # las de la búsqueda: se descartan solo con decisión explícita y motivo
        d = por_id.get(nid)
        if d and not d["pertinente"] and d["motivo"]:
            descartadas.append({"nota_id": nid, "motivo": d["motivo"]})
        else:
            motivo = (d or {}).get("motivo") or ("descartada sin motivo: se mantiene" if d else "sin decisión: se mantiene")
            pertinentes.append({"nota_id": nid, "motivo": motivo, "origen": "búsqueda"})
    for nid, d in por_id.items():   # las agregadas desde la historia completa
        if nid not in recuperadas and d["pertinente"]:
            pertinentes.append({"nota_id": nid, "motivo": d["motivo"], "origen": "historia"})
    return pertinentes, descartadas


def revisar(paciente_id):
    """Ejecuta el agente para un paciente. Devuelve la decisión, la traza de tools y la skill usada."""
    skill = skills.cargar(SKILL)
    lectura, tools = _tools(skill, paciente_id)
    max_pasos = int(skill.meta.get("max_pasos", 4))

    # Paso 0, fijo: la búsqueda léxica. La conversación arranca con esa llamada y su resultado.
    primero = skill.meta["primer_paso"]
    busqueda = lectura[primero].invoke({})
    recuperadas = [n["nota_id"] for n in busqueda["notas"]]
    vistas = set(recuperadas)
    traza = [{"paso": 0, "tool": primero, "decide": "flujo (primer paso fijo)", "notas": recuperadas}]
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    msgs = [SystemMessage(skill.instrucciones),
            HumanMessage("Revisá la evidencia de antecedentes de neumonía de este paciente. "
                         "Terminá llamando a registrar_decision."),
            AIMessage(content="", tool_calls=[{"name": primero, "args": {}, "id": "paso_0"}]),
            ToolMessage(_json(busqueda), tool_call_id="paso_0")]

    chat = llm.chat_con_tools(list(tools.values()))
    for paso in range(1, max_pasos + 1):
        resp = chat.invoke(msgs)
        msgs.append(resp)
        if not resp.tool_calls:
            traza.append({"paso": paso, "tool": None, "decide": "LLM (respondió sin llamar a una tool)"})
            msgs.append(HumanMessage("Terminá llamando a registrar_decision."))
            continue
        for tc in resp.tool_calls:
            nombre = tc["name"]
            if nombre == "registrar_decision":
                traza.append({"paso": paso, "tool": nombre, "decide": "LLM"})
                pertinentes, descartadas = _validar(tc.get("args"), vistas, recuperadas, traza)
                return {"decidio": True, "pertinentes": pertinentes, "descartadas": descartadas,
                        "busqueda": recuperadas, "traza": traza, "pasos": paso,
                        "skill": f"{skill.nombre} v{skill.version}", "modelo": llm.modelo_nombre()}
            if nombre in tools:
                try:
                    salida = tools[nombre].invoke({})   # las tools de lectura no tienen argumentos
                except Exception as exc:
                    salida = {"error": f"{type(exc).__name__}: {exc}"}
                if nombre == "obtener_historia_clinica" and "notas" in salida:
                    vistas |= {n["nota_id"] for n in salida["notas"]}
            else:
                salida = {"error": f"La tool {nombre} no está disponible."}
            traza.append({"paso": paso, "tool": nombre, "decide": "LLM"})
            msgs.append(ToolMessage(_json(salida), tool_call_id=tc["id"]))
    raise AgenteError(f"El agente no llamó a registrar_decision dentro del tope de {max_pasos} pasos.", traza)
