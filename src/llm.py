"""LLM compatible con OpenAI/Groq: resumen opcional y nota clínica requerida al finalizar."""
import json
import os


class NoteGenerationError(RuntimeError):
    """La nota clínica no pudo generarse o no pasó la verificación."""


def disponible():
    return bool(os.getenv("LLM_API_KEY"))

def modelo_nombre():
    return os.getenv("LLM_MODEL", "gpt-4o-mini")

def invocar(prompt: str, sistema: str | None = None) -> str:
    """`sistema` (opcional) va como mensaje de sistema; así se pasan las instrucciones de una skill."""
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=modelo_nombre(), api_key=os.getenv("LLM_API_KEY"),
                     base_url=os.getenv("LLM_BASE_URL") or None, temperature=0)
    return llm.invoke([("system", sistema), ("human", prompt)] if sistema else prompt).content


def generar_nota_consulta(state, review=None):
    if not disponible():
        raise NoteGenerationError("Para finalizar la consulta, configura LLM_API_KEY.")

    from src import nodes

    base = nodes._prompt(state, nodes._bloques(state))
    review_context = json.dumps({
        "estado": (review or {}).get("estado"),
        "comentario": (review or {}).get("comentario"),
        "resumen_editado": (review or {}).get("resumen_editado"),
    }, ensure_ascii=False)
    prompt = f"""Redactá la nota clínica final de esta preconsulta para el historial del paciente.
Usá exclusivamente las fuentes del contexto. Conservá los cuatro títulos y el orden indicados en las instrucciones,
reproducí exactamente probabilidad y clase, citá solo antecedentes recuperados, y no agregues diagnóstico ni
recomendaciones. Incorporá la revisión del profesional como contexto, sin cambiar mediciones ni el resultado del
clasificador. Devolvé únicamente la nota, sin introducción ni bloques de código.

Paciente: {state["paciente_id"]}
{base}

REVISIÓN DEL PROFESIONAL (puede estar vacía):
{review_context}"""
    try:
        note = invocar(prompt).strip()
    except Exception as exc:
        raise NoteGenerationError(
            f"No se pudo generar la nota con {modelo_nombre()} ({type(exc).__name__}). La consulta sigue abierta."
        ) from exc
    if not note:
        raise NoteGenerationError("El LLM devolvió una nota vacía. La consulta sigue abierta.")

    checked = nodes.verificar({
        **state,
        "resumen": note,
        "generador": f"llm:{modelo_nombre()}",
    })
    if not checked["verificacion"]["ok"]:
        failed = ", ".join(key for key, passed in checked["verificacion"].items() if key != "ok" and not passed)
        raise NoteGenerationError(
            f"La nota del LLM no pasó la verificación ({failed}). La consulta sigue abierta; podés reintentar."
        )
    return note, f"llm:{modelo_nombre()}"
