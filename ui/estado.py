"""Estado de la sesión y motor del flujo. Las consultas, revisiones y notas se conservan en SQLite."""
import datetime, json, uuid
import streamlit as st
from src import database

try:
    from src.graph import run as _run; MOTOR = "LangGraph"
except Exception:                                    # langgraph no instalado: mismo flujo, ejecutor secuencial
    from src.pipeline import run as _run; MOTOR = "ejecutor secuencial (langgraph no instalado)"

# Lo que la sesión guarda por paciente; al finalizar la consulta se borra todo.
SESION = ("fichas", "resultados", "revision", "chats", "etapa", "borradores", "notas_guardadas")

def init():
    for k in SESION:
        st.session_state.setdefault(k, {})

def ficha(pid): return st.session_state.fichas.get(pid)
def resultado(pid): return st.session_state.resultados.get(pid)
def revision(pid): return st.session_state.revision.get(pid)
def borrador(pid): return st.session_state.borradores.get(pid)
def nota_guardada(pid): return st.session_state.notas_guardadas.get(pid)

def enviar_ficha(pid, f):
    """El paciente envía: se guarda la ficha y se invalida cualquier resultado anterior (el médico debe revisar)."""
    f = {**f, "ts": datetime.datetime.now().isoformat(timespec="seconds"), "version": uuid.uuid4().hex[:8]}  # reinicia la revisión
    st.session_state.fichas[pid] = f
    for k in ("resultados", "revision", "borradores", "notas_guardadas"):
        st.session_state[k].pop(pid, None)
    st.session_state.etapa[pid] = "revision"

def ejecutar(pid, datos, extra, correcciones, usar_llm):
    s = _run(pid, datos, usar_llm=usar_llm, extra=extra, correcciones=correcciones)
    if s["ruta"] == "predecir":
        st.session_state.resultados[pid] = s
        st.session_state.etapa[pid] = "resultado"
        for k in ("revision", "borradores", "notas_guardadas"):   # nueva consulta: nueva revisión y nueva nota
            st.session_state[k].pop(pid, None)
    return s

def _consulta(pid):
    s = resultado(pid) or {}
    if "consulta_id" not in s:
        raise RuntimeError(f"No hay una consulta persistida para el paciente {pid}")
    return s

def _ahora():
    return datetime.datetime.now().isoformat(timespec="seconds")

def guardar_revision(pid, estado, comentario=None):
    rev = {"estado": estado, "comentario": comentario, "ts": _ahora()}
    database.save_review(_consulta(pid)["consulta_id"], rev)
    st.session_state.revision[pid] = rev

def deshacer_revision(pid):
    """Quita la marca de la sesión y deja registrado en SQLite que se deshizo."""
    if revision(pid):
        database.save_review(_consulta(pid)["consulta_id"], {"estado": "Marca deshecha por el profesional", "ts": _ahora()})
    st.session_state.revision.pop(pid, None)

def generar_borrador(pid):
    """El LLM redacta el borrador de la nota con la skill; no se guarda nada todavía."""
    from src import nota
    st.session_state.borradores[pid] = nota.generar_borrador(_consulta(pid), revision(pid))

def descartar_borrador(pid):
    st.session_state.borradores.pop(pid, None)

def guardar_nota(pid, cuerpo):
    """Guarda en el historial la nota que aprobó el profesional (editada o no). Una sola por consulta."""
    from src import nota
    nota_id = nota.guardar(_consulta(pid), borrador(pid), cuerpo)
    st.session_state.notas_guardadas[pid] = nota_id
    st.session_state.borradores.pop(pid, None)
    return nota_id

def cerrar_consulta(pid):
    """Finaliza la consulta y limpia la sesión del paciente. No genera ni guarda nota: si había un borrador sin
    guardar, se descarta. Devuelve el ID de la nota guardada en esta consulta, si la hubo."""
    from src import nodes
    database.close_consultation(_consulta(pid)["consulta_id"], _ahora())
    guardada = nota_guardada(pid)
    nodes.reset_retriever()
    for k in SESION:
        st.session_state[k].pop(pid, None)
    prefijos = tuple(f"{x}_{pid}_" for x in ("pf", "mr", "sim")) +                tuple(f"{x}_{pid}" for x in ("modo", "llm", "txt", "com", "grp", "nota"))
    for k in [k for k in st.session_state if isinstance(k, str) and k.startswith(prefijos)]:
        del st.session_state[k]
    return guardada

def state_obj(pid):
    """Panel «Estado { }»: lo que el sistema sabe de este paciente."""
    s, f, r = resultado(pid), ficha(pid), revision(pid)
    if not s:
        return {"paciente_id": pid, "ficha_enviada": f, "resultado": None}
    return {"paciente": {"id": pid, "declarado": s.get("extra"), "signos": s.get("datos"), "validacion": s.get("validacion")},
            "clasificador": {"probabilidad": round(s["probabilidad"], 3), "clase": s["clase"],
                             "shap": {d["clave"]: round(d["contribucion"], 3) for d in s["explicacion"]["todas"]},
                             "base": round(s["explicacion"]["base"], 3)},
            "historial": {**s.get("rag", {}), "recuperadas": [n["nota_id"] for n in s["notas"]],
                          "debajo_del_umbral": [n["nota_id"] for n in s.get("notas_descartadas", [])]},
            "resumen": {"generador": s.get("generador"), "verificacion": s.get("verificacion")},
            "revision": r or "sin observaciones", "nota_guardada": nota_guardada(pid)}
