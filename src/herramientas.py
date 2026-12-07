"""Tools del agente sobre el historial clínico. Todas se apoyan en las mismas funciones SQL de `src/database.py`
(`get_patient` y `list_notes(paciente_id)`), que también usa la pantalla Historial.

`tools_para(paciente_id)` devuelve las tools ya fijadas a un paciente: no reciben argumentos, así que un LLM que las
invoque no puede pedir datos de otro paciente (ni por error ni por un texto inyectado en una nota)."""
from src import database
from src.rag import recuperar_notas_paciente

ORIGEN_LLM = "consulta previa (nota generada por LLM)"
ORIGEN_REGISTRO = "registro clínico"


def buscar_antecedentes_neumonia(paciente_id):
    """Evidencia para el resumen de preconsulta: solo las notas pertinentes a neumonía (top-k sobre el umbral)."""
    r = recuperar_notas_paciente(paciente_id)
    return {"paciente_id": paciente_id, "indexadas": r["indexadas"],
            "notas": [{k: n[k] for k in ("nota_id", "fecha", "tipo", "texto", "score")} for n in r["recuperadas"]]}


def obtener_historia_clinica(paciente_id):
    """Historia completa: datos del paciente y TODAS sus notas en orden cronológico (de la más antigua a la más reciente).
    `origen` distingue las notas del registro clínico de las redactadas por el LLM al finalizar consultas previas."""
    paciente = database.get_patient(paciente_id)
    notas = database.list_notes(paciente_id).sort_values(["fecha", "nota_id"], kind="stable")
    return {
        "paciente": paciente,
        "notas": [{"nota_id": n["nota_id"], "fecha": n["fecha"], "tipo": n["tipo"], "texto": n["texto"],
                   "origen": ORIGEN_LLM if isinstance(n["generador"], str) and n["generador"] else ORIGEN_REGISTRO}
                  for n in notas.to_dict("records")],
    }


def tools_para(paciente_id):
    """Las tools como StructuredTool de LangChain, fijadas a `paciente_id` (sin argumentos para el LLM)."""
    from langchain_core.tools import StructuredTool

    return [
        StructuredTool.from_function(
            lambda: buscar_antecedentes_neumonia(paciente_id), name="buscar_antecedentes_neumonia",
            description="Busca antecedentes de neumonía en el historial del paciente actual y devuelve solo las "
                        "notas pertinentes, ordenadas por relevancia."),
        StructuredTool.from_function(
            lambda: obtener_historia_clinica(paciente_id), name="obtener_historia_clinica",
            description="Devuelve los datos del paciente actual y todas sus notas clínicas en orden cronológico, "
                        "para resumir su historia completa."),
    ]
