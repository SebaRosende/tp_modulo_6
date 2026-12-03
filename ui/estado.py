"""Estado de la sesión y motor del flujo. Una ficha por paciente: lo que envió (formulario o chat), el resultado del
flujo y la revisión del profesional. Las revisiones se persisten en runs/revisiones.jsonl (auditoría)."""
import datetime, json, uuid
import streamlit as st
from src.config import RUNS

try:
    from src.graph import run as _run; MOTOR = "LangGraph"
except Exception:                                    # langgraph no instalado: mismo flujo, ejecutor secuencial
    from src.pipeline import run as _run; MOTOR = "ejecutor secuencial (langgraph no instalado)"

def init():
    for k in ("fichas", "resultados", "revision", "chats", "etapa"):
        st.session_state.setdefault(k, {})

def ficha(pid): return st.session_state.fichas.get(pid)
def resultado(pid): return st.session_state.resultados.get(pid)
def revision(pid): return st.session_state.revision.get(pid)

def enviar_ficha(pid, f):
    """El paciente envía: se guarda la ficha y se invalida cualquier resultado anterior (el médico debe revisar)."""
    f = {**f, "ts": datetime.datetime.now().isoformat(timespec="seconds"), "version": uuid.uuid4().hex[:8]}  # reinicia la revisión
    st.session_state.fichas[pid] = f
    st.session_state.resultados.pop(pid, None)
    st.session_state.revision.pop(pid, None)
    st.session_state.etapa[pid] = "revision"

def ejecutar(pid, datos, extra, correcciones, usar_llm):
    s = _run(pid, datos, usar_llm=usar_llm, extra=extra, correcciones=correcciones)
    if s["ruta"] == "predecir":
        st.session_state.resultados[pid] = s
        st.session_state.etapa[pid] = "resultado"
        st.session_state.revision.pop(pid, None)
    return s

def guardar_revision(pid, estado, comentario=None, resumen_editado=None):
    rev = {"estado": estado, "comentario": comentario, "resumen_editado": resumen_editado,
           "ts": datetime.datetime.now().isoformat(timespec="seconds")}
    st.session_state.revision[pid] = rev
    RUNS.mkdir(exist_ok=True)
    s = resultado(pid) or {}
    with open(RUNS / "revisiones.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"paciente_id": pid, "probabilidad": s.get("probabilidad"), **rev}, ensure_ascii=False) + "\n")

def finalizar(pid):
    """Cierra la consulta: registra el cierre y borra de la sesión todo lo de este paciente (ficha, formulario, chat,
    resultado, revisión y campos de las pantallas). Lo ya registrado en runs/*.jsonl se conserva."""
    rev = revision(pid) or {}
    RUNS.mkdir(exist_ok=True)
    with open(RUNS / "revisiones.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"paciente_id": pid, "estado": "Consulta finalizada", "revision_final": rev.get("estado"),
                            "ts": datetime.datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False) + "\n")
    for k in ("fichas", "resultados", "revision", "chats", "etapa"):
        st.session_state[k].pop(pid, None)
    prefijos = tuple(f"{x}_{pid}_" for x in ("pf", "mr", "sim")) + tuple(f"{x}_{pid}" for x in ("modo", "llm", "txt", "com", "grp"))
    for k in [k for k in st.session_state if isinstance(k, str) and k.startswith(prefijos)]:
        del st.session_state[k]

def deshacer_revision(pid):
    st.session_state.revision.pop(pid, None)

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
            "revision": r or "pendiente"}
