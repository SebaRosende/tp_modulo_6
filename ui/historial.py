"""Historial clínico simulado del paciente seleccionado."""
import streamlit as st
from src import database
from ui import estado
from ui.comun import html_block, note_card


@st.cache_data
def _notas():
    return database.list_notes().to_dict("records")


def render(pid):
    st.header("Historial del paciente")
    st.caption(f"Historia clínica simulada · {pid}")
    notas = [n for n in _notas() if n["paciente_id"] == pid]
    if not notas:
        st.info("No hay notas clínicas para este paciente.")
        return

    resultado = estado.resultado(pid)
    if resultado:
        recuperadas = {n["nota_id"] for n in resultado.get("notas", [])}
        st.caption("La marca indica si el RAG recuperó la nota para esta consulta; las demás siguen siendo parte del historial.")
    else:
        recuperadas = set()
        st.info("Se muestran todas las notas. La selección del RAG aparecerá después de ejecutar la predicción.")

    for nota in sorted(notas, key=lambda n: n["fecha"], reverse=True):
        if resultado:
            marca = ("<span class=\"pill ok\">Recuperada por RAG</span>" if nota["nota_id"] in recuperadas
                     else "<span class=\"pill pend\">No recuperada por RAG</span>")
        else:
            marca = ""
        html_block(marca + note_card(nota))
