"""Historial clínico simulado del paciente seleccionado y resumen de la historia generado por LLM (solo se muestra)."""
import streamlit as st
from src import database, historia, llm
from ui import estado
from ui.comun import html_block, note_card


def _resumen(pid, notas):
    """Botón y resultado del resumen de historia. Vive en la sesión: no se guarda en la base. Si cambian las notas del
    paciente (p. ej. se finalizó una consulta), el resumen anterior se descarta."""
    guardados = st.session_state.setdefault("resumenes_historia", {})
    ids = sorted(n["nota_id"] for n in notas)
    if pid in guardados and guardados[pid]["notas_ids"] != ids:
        guardados.pop(pid)

    hay_llm = llm.disponible()
    if st.button("Generar resumen de la historia (LLM)", key=f"hist_res_{pid}", disabled=not hay_llm):
        with st.spinner("Redactando el resumen de la historia…"):
            try:
                r = historia.resumir_historia(pid)
                guardados[pid] = {**r, "notas_ids": ids}
            except historia.HistoriaError as exc:
                guardados.pop(pid, None)
                st.error(str(exc))
    if not hay_llm:
        st.caption("Configurá LLM_API_KEY para generar el resumen de la historia.")

    if pid in guardados:
        r = guardados[pid]
        with st.container(border=True):
            st.markdown(r["texto"])
            st.caption(f"Generado por {r['generador']} · verificado · solo se muestra, no se guarda en el historial.")


def render(pid):
    st.header("Historial del paciente")
    st.caption(f"Historia clínica simulada · {pid}")
    notas = database.list_notes(pid).to_dict("records")   # SQL: WHERE paciente_id = ? (misma función que las tools)
    if not notas:
        st.info("No hay notas clínicas para este paciente.")
        return

    _resumen(pid, notas)

    resultado = estado.resultado(pid)
    agente = (resultado or {}).get("rag", {}).get("agente") or {}
    agregadas = {p["nota_id"] for p in agente.get("pertinentes", []) if p["origen"] == "historia"} if agente.get("decidio") else set()
    descartadas = {d["nota_id"] for d in agente.get("descartadas", [])} if agente.get("decidio") else set()
    if resultado:
        recuperadas = {n["nota_id"] for n in resultado.get("notas", [])}
        st.caption("La marca indica si la nota se usó como evidencia en esta consulta (por la búsqueda del RAG o porque "
                   "el agente la agregó); las demás siguen siendo parte del historial.")
    else:
        recuperadas = set()
        st.info("Se muestran todas las notas. La selección del RAG aparecerá después de ejecutar la predicción.")

    for nota in sorted(notas, key=lambda n: n["fecha"], reverse=True):
        nid = nota["nota_id"]
        if not resultado:
            marca = ""
        elif nid in agregadas:
            marca = "<span class=\"pill ok\">Agregada por el agente</span>"
        elif nid in descartadas:
            marca = "<span class=\"pill pend\">Descartada por el agente</span>"
        elif nid in recuperadas:
            marca = "<span class=\"pill ok\">Recuperada por RAG</span>"
        else:
            marca = "<span class=\"pill pend\">No recuperada por RAG</span>"
        html_block(marca + note_card(nota))
