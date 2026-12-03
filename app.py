"""Preconsulta · neumonía — interfaz de prueba (Streamlit): pantallas Paciente, Médico y Explicabilidad sobre el
flujo real (modelo de ML, RAG y resumen verificado).
Uso: streamlit run app.py"""
import json
import streamlit as st
from dotenv import load_dotenv; load_dotenv()
from ui import estado, explica, historial, medico, paciente
from ui.comun import css, pacientes

st.set_page_config(page_title="Preconsulta · Neumonía", page_icon="🩺", layout="wide")
css(); estado.init()

PANTALLAS = {"Paciente": {"A": "Formulario", "B": "Chat"},
             "Médico": {"A": "Resumen y evidencia", "B": "Nota clínica", "C": "Cómo se generó"},
             "Explicabilidad": {"A": "Por variable", "B": "Reglas", "C": "¿Qué cambiaría?", "D": "Errores y fairness"},
             "Historial": {"A": "Notas clínicas"}}

pac = pacientes()

ETIQUETAS = [f"{r.paciente_id} · {r.nombre}" for r in pac.itertuples()]

def _estado_txt(pid):
    return "resumen listo" if estado.resultado(pid) else ("preconsulta enviada" if estado.ficha(pid) else "sin preconsulta")

def _cargar_ejemplo():
    """Callback (corre antes de dibujar los widgets, por eso puede cambiar la pantalla elegida)."""
    pid = st.session_state["paciente"].split(" · ")[0]
    paciente.cargar_ejemplo(pid)
    f, errores = paciente.ficha_desde_form(pid)
    if errores:      # P003: temperatura 3,79 -> el paciente tiene que aceptar la sugerencia antes de enviar
        st.session_state["pantalla"] = "Paciente"; st.session_state["var_Paciente"] = "A"
    else:
        estado.enviar_ficha(pid, f); st.session_state["pantalla"] = "Médico"

def _query_params():
    """Enlaces directos: ?screen=paciente|medico|explica&v=A..D&caso=P001[&demo=1].
    demo=1 carga la ficha de ejemplo, la envía y ejecuta la predicción (sin LLM) para mostrar el resultado."""
    if st.session_state.get("_qp"):
        return
    st.session_state["_qp"] = True
    q = st.query_params
    nombres = {"paciente": "Paciente", "medico": "Médico", "explica": "Explicabilidad", "historial": "Historial"}
    pant = nombres.get(q.get("screen", ""))
    if pant:
        st.session_state["pantalla"] = pant
        if q.get("v") in PANTALLAS[pant]: st.session_state[f"var_{pant}"] = q["v"]
    caso = next((e for e in ETIQUETAS if e.startswith(q.get("caso", "?") + " ")), None)
    if caso:
        st.session_state["paciente"] = caso
        if q.get("demo") == "1":
            pid = caso.split(" · ")[0]
            paciente.cargar_ejemplo(pid)
            f, errores = paciente.ficha_desde_form(pid)
            if not errores:
                estado.enviar_ficha(pid, f)
                estado.ejecutar(pid, f["datos"], f["extra"], f["correcciones"], usar_llm=False)

_query_params()

with st.sidebar:
    st.markdown("### 🩺 Preconsulta")
    st.caption("Asistente previo a la consulta · neumonía")
    pid = st.selectbox("Paciente (caso)", ETIQUETAS, key="paciente").split(" · ")[0]
    st.caption(f"Estado: {_estado_txt(pid)}")
    pantalla = st.radio("Pantalla", list(PANTALLAS), key="pantalla")
    if pantalla == "Historial":
        variante = None
    else:
        vars_ = PANTALLAS[pantalla]
        variante = st.radio("Variante", list(vars_), format_func=lambda v: f"{v} · {vars_[v]}", key=f"var_{pantalla}")
    st.divider()
    st.button("Cargar ejemplo preparado", on_click=_cargar_ejemplo,
              help="Rellena el formulario del paciente con la ficha de ejemplo y la envía al equipo médico "
                   "(P001: caso con antecedentes; P003: dato mal tipeado y pulso sin medir).")
    st.caption(f"Motor del flujo: {estado.MOTOR}")
    with st.expander("Estado { }"):
        st.code(json.dumps(estado.state_obj(pid), ensure_ascii=False, indent=2, default=str), language="json")
    st.caption("Prueba de concepto académica con historias clínicas **simuladas**. No es una herramienta diagnóstica.")

fila = pac[pac.paciente_id == pid].iloc[0]
if st.session_state.get("_aviso"):
    st.success(st.session_state.pop("_aviso"))
if st.session_state.get("_error"):
    st.error(st.session_state.pop("_error"))
if pantalla == "Paciente":
    (paciente.render_formulario if variante == "A" else paciente.render_chat)(pid, fila)
elif pantalla == "Médico":
    medico.render(pid, fila, variante)
elif pantalla == "Historial":
    historial.render(pid)
else:
    explica.render(pid, fila, variante)
