"""Prueba de la interfaz sin navegador (streamlit.testing.AppTest): recorre las pantallas con un caso con
antecedentes, una corrección de dato, un caso problemático y el chat. Ejecutar: python -m tests.test_app"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
os.environ["LLM_API_KEY"] = ""      # los tests de interfaz usan la plantilla (sin costo ni variabilidad del LLM)
_TEST_DB = TemporaryDirectory()
os.environ["PRECONSULTA_DB_PATH"] = str(Path(_TEST_DB.name) / "test.sqlite3")
from src import database, llm
database.DB_PATH = Path(os.environ["PRECONSULTA_DB_PATH"])
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")

T = 180

def _app():
    at = AppTest.from_file(APP, default_timeout=T); at.run(); assert not at.exception, at.exception
    return at

def _btn(at, texto):
    return next(b for b in at.button if b.label.startswith(texto))

def _ok(at):
    assert not at.exception, [e.value for e in at.exception]

def _md(at):
    return "\n".join(m.value for m in at.markdown)

def test_motivo_tiene_limite_de_caracteres():
    at = _app()
    campo = next(x for x in at.text_area if x.label == "Contanos con tus palabras")
    assert campo.proto.max_chars == 500

def test_historial_muestra_todas_las_notas_y_marca_las_recuperadas():
    at = _app()
    pac(at, "P001")
    _btn(at.sidebar, "Cargar ejemplo").click().run(); _ok(at)
    _btn(at, "Confirmar datos y ejecutar predicción").click().run(); _ok(at)
    at.sidebar.radio(key="pantalla").set_value("Historial").run(); _ok(at)
    md = _md(at)
    assert all(f"N00{i}" in md for i in range(1, 5))
    assert "Recuperada por RAG" in md and "No recuperada por RAG" in md

def test_historial_resumen_llm_se_muestra_y_no_se_guarda():
    from tests.test_historia import CUERPO_P001
    at = _app()
    pac(at, "P001")
    at.sidebar.radio(key="pantalla").set_value("Historial").run(); _ok(at)
    assert _btn(at, "Generar resumen de la historia").disabled          # sin LLM_API_KEY
    notas_antes = len(database.list_notes("P001"))
    with patch.object(llm, "disponible", return_value=True), patch.object(llm, "invocar", return_value=CUERPO_P001):
        at.run(); _ok(at)
        _btn(at, "Generar resumen de la historia").click().run(); _ok(at)
    md = _md(at)
    assert "Resumen de historia clínica" in md and "Marta Quiroga (P001)" in md and "### Antecedentes respiratorios" in md
    assert len(database.list_notes("P001")) == notas_antes               # solo se muestra

def pac(at, pid):
    sb = at.sidebar.selectbox(key="paciente")
    sb.set_value(next(o for o in sb.options if o.startswith(pid))).run(); _ok(at)

def ir(at, pantalla, variante="A"):
    at.sidebar.radio(key="pantalla").set_value(pantalla).run(); _ok(at)
    at.sidebar.radio(key=f"var_{pantalla}").set_value(variante).run(); _ok(at)

def test_caso_con_antecedentes():
    """P001 (con antecedentes): ejemplo -> revisión del médico -> predicción -> 3 vistas + explicabilidad."""
    at = _app()
    pac(at, "P001")
    _btn(at.sidebar, "Cargar ejemplo").click().run(); _ok(at)
    assert at.sidebar.radio(key="pantalla").value == "Médico"
    assert any("Revisión previa a la predicción" in s.value for s in at.subheader)     # aún no hay predicción
    _btn(at, "Confirmar datos y ejecutar predicción").click().run(); _ok(at)
    md = _md(at)
    assert "Resumen para revisión" in md and "N002" in md and "Alergias a medicamentos" in md
    for v in ("B", "C"):
        ir(at, "Médico", v)
    assert "Verificación automática" in _md(at)
    ir(at, "Médico", "A")
    # Ya no están Marcar como revisado ni Editar; la sugerencia de documentar aparece (estimación positiva).
    assert not any(b.label in ("Marcar como revisado", "Editar") for b in at.button)
    assert any("Se sugiere documentar" in i.value and "estimación positiva" in i.value for i in at.info)
    assert _btn(at, "Generar nota nueva").disabled                                     # sin LLM_API_KEY
    # Predicción incorrecta, desde el panel Clasificador: queda registrada y se puede deshacer.
    _btn(at, "Predicción incorrecta").click().run(); _ok(at)
    next(x for x in at.text_input if x.label.startswith("¿Qué está mal?")).set_value("Rx sin infiltrado").run(); _ok(at)
    _btn(at, "Registrar").click().run(); _ok(at)
    assert any("Predicción marcada como incorrecta" in w.value and "Rx sin infiltrado" in w.value for w in at.warning)
    assert "marcaste la predicción como incorrecta" in next(i.value for i in at.info if "Se sugiere" in i.value)
    _btn(at, "Deshacer").click().run(); _ok(at)
    assert _btn(at, "Predicción incorrecta")
    for v in "ABCD":
        ir(at, "Explicabilidad", v)
    ir(at, "Explicabilidad", "A")
    assert any("Comprobación" in s.value for s in at.success)                          # base + aportes = predicción

def test_caso_sin_antecedentes_con_correccion():
    """P003 (sin antecedentes): 3,79 °C -> sugerencia 37,9 -> envío; FC sin medir -> el modelo corre igual."""
    at = _app()
    pac(at, "P003")
    _btn(at.sidebar, "Cargar ejemplo").click().run(); _ok(at)
    assert at.sidebar.radio(key="pantalla").value == "Paciente"                         # hay un dato a corregir
    _btn(at, "¿Quisiste decir 37,9").click().run(); _ok(at)
    _btn(at, "Enviar al equipo médico").click().run(); _ok(at)
    ir(at, "Médico", "A")
    assert "corregido" in _md(at)
    _btn(at, "Confirmar datos y ejecutar predicción").click().run(); _ok(at)
    md = _md(at)
    assert "No se encontraron antecedentes relevantes" in md and "frecuencia cardíaca" in md

def test_dato_obligatorio_faltante():
    """P002: sin SpO₂ el médico ve el aviso y el modelo no se ejecuta."""
    at = _app()
    pac(at, "P002")
    _btn(at.sidebar, "Cargar ejemplo").click().run(); _ok(at)
    assert any("SpO" in w.value for w in at.warning)
    _btn(at, "Confirmar datos y ejecutar predicción").click().run(); _ok(at)
    assert any("No se ejecutó el modelo" in w.value for w in at.warning)
    ir(at, "Explicabilidad", "A")
    assert any("Todavía no hay una predicción" in i.value for i in at.info)

def test_volver_a_predecir():
    """El médico completa la SpO₂ que faltaba, predice, vuelve a revisar (conserva lo editado), cambia y re-predice."""
    at = _app()
    pac(at, "P002")
    _btn(at.sidebar, "Cargar ejemplo").click().run(); _ok(at)
    campo = lambda: next(x.key for x in at.text_input if "Saturación" in x.label)
    at.text_input(key=campo()).set_value("91").run(); _ok(at)
    _btn(at, "Confirmar datos y ejecutar predicción").click().run(); _ok(at)
    p1 = at.session_state["resultados"]["P002"]["probabilidad"]
    _btn(at, "← Volver a revisar datos").click().run(); _ok(at)
    assert at.text_input(key=campo()).value == "91"
    at.text_input(key=campo()).set_value("97").run(); _ok(at)
    _btn(at, "Confirmar datos y ejecutar predicción").click().run(); _ok(at)
    s = at.session_state["resultados"]["P002"]
    assert s["datos"]["spo2"] == 97 and s["probabilidad"] != p1 and "P002" not in at.session_state["revision"]
    # Nota nueva: el LLM redacta un borrador, el profesional lo edita y lo guarda en el historial (una sola vez).
    cuerpo = "### Motivo y datos declarados\nTos y fiebre desde ayer.\n\n### Revisión del profesional\nSin observaciones."
    with patch.object(llm, "disponible", return_value=True), patch.object(llm, "invocar", return_value=cuerpo), \
         patch.object(llm, "modelo_nombre", return_value="test-model"):
        at.run(); _ok(at)
        _btn(at, "Generar nota nueva").click().run(); _ok(at)
        assert any("La nota no cumple" in w.value for w in at.warning)                 # faltan secciones: se avisa
        assert any("Hay un borrador sin guardar" in c.value for c in at.caption)
        area = next(x for x in at.text_area if x.label.startswith("Cuerpo de la nota"))
        area.set_value(cuerpo + "\nEditado por el profesional.").run(); _ok(at)
        _btn(at, "Guardar en el historial").click().run(); _ok(at)
        nota_id = at.session_state["notas_guardadas"]["P002"]
        assert _btn(at, f"Nota guardada ({nota_id})").disabled
        # Cierre: finalizar la consulta limpia a P002 y deja el formulario vacío del siguiente paciente.
        _btn(at, "Finalizar consulta").click().run(); _ok(at)
    assert at.sidebar.radio(key="pantalla").value == "Paciente"
    assert at.sidebar.selectbox(key="paciente").value.startswith("P003")
    assert "P002" not in at.session_state["fichas"] and "P002" not in at.session_state["resultados"]
    assert any(f"Consulta de P002 finalizada con la nota {nota_id}" in x.value for x in at.success)
    assert next(x for x in at.text_input if x.label.startswith("Temperatura")).value == ""
    saved_notes = database.list_notes("P002")
    generated = saved_notes[saved_notes["consulta_id"] == s["consulta_id"]].iloc[0]
    assert generated["nota_id"] == nota_id and generated["texto"].startswith("## Nota de preconsulta")
    assert generated["texto"].endswith("Editado por el profesional.")
    assert generated["generador"] == "llm:test-model · skill nota-clinica-consulta v1 · editada por el profesional"
    assert database.list_consultations("P002")[0]["estado"] == "finalizada"
    pac(at, "P002")
    at.sidebar.radio(key="pantalla").set_value("Historial").run(); _ok(at)
    assert "Editado por el profesional." in _md(at) and "editada por el profesional" in _md(at)

def test_finalizar_sin_nota():
    """Finalizar no genera ni guarda nota: la consulta queda cerrada y el historial no cambia."""
    at = _app()
    pac(at, "P004")
    _btn(at.sidebar, "Cargar ejemplo").click().run(); _ok(at)
    _btn(at, "Confirmar datos y ejecutar predicción").click().run(); _ok(at)
    cid = at.session_state["resultados"]["P004"]["consulta_id"]
    notas_antes = len(database.list_notes("P004"))
    _btn(at, "Finalizar consulta").click().run(); _ok(at)
    assert any("Consulta de P004 finalizada sin nota" in x.value for x in at.success)
    assert len(database.list_notes("P004")) == notas_antes
    assert next(c for c in database.list_consultations("P004") if c["consulta_id"] == cid)["estado"] == "finalizada"

def test_chat():
    """Chat (P006): valida, repregunta y arma la ficha."""
    at = _app()
    pac(at, "P006")
    ir(at, "Paciente", "B")
    for r in ["Tos y fiebre desde ayer", "3.86", "Sí", "97", "18", "No lo puedo medir", "No", "No", "No", "No", "Ninguna", "No sé"]:
        at.chat_input[0].set_value(r).run(); _ok(at)
    _btn(at, "Enviar al equipo médico").click().run(); _ok(at)
    ir(at, "Médico", "A")
    _btn(at, "Confirmar datos y ejecutar predicción").click().run(); _ok(at)
    md = _md(at)
    assert "38.6 °C" in md or "38,6" in md, md[:500]
    assert "frecuencia cardíaca" in md and "alergias a medicamentos" in md

if __name__ == "__main__":
    for f in (test_motivo_tiene_limite_de_caracteres, test_historial_muestra_todas_las_notas_y_marca_las_recuperadas, test_historial_resumen_llm_se_muestra_y_no_se_guarda, test_caso_con_antecedentes, test_caso_sin_antecedentes_con_correccion, test_dato_obligatorio_faltante, test_volver_a_predecir, test_finalizar_sin_nota, test_chat):
        f(); print("OK", f.__name__)
    print("tests de interfaz OK")
