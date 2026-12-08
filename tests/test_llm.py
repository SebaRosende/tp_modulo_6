"""Nota de preconsulta con la skill `nota-clinica-consulta` y un LLM simulado (sin llamadas externas): borrador,
verificación, edición del profesional, una sola nota por consulta y la sugerencia de documentar."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import database, llm, nodes, nota, skills


def _consulta():
    state = {
        "paciente_id": "P001",
        "datos": {"edad": 72, "sexo": "F", "temperatura": 38.6, "spo2": 91, "fr": 24, "fc": 100,
                  "tos_productiva": True, "disnea": True, "dolor_pleuritico": False, "epoc": True},
        "extra": {"motivo": "Tos y fiebre", "alergias": "Ninguna"},
        "correcciones": [],
        "usar_llm": False,
    }
    for paso in (nodes.validar, nodes.predecir, nodes.recuperar, nodes.resumir, nodes.verificar):
        state.update(paso(state))
    state["consulta_id"] = database.save_consultation(state)
    return state


def _cuerpo(state, revision="Sin observaciones."):
    B = nodes._bloques(state)
    return f"""### Motivo y datos declarados
Tos y fiebre. Temperatura 38.6 °C, SpO₂ 91 %, tos productiva y disnea.

### Estimación del clasificador
Probabilidad {B['prob']}, clase {B['clase']}: estimación del modelo, no un diagnóstico.

### Antecedentes citados
Neumonía adquirida en la comunidad con infiltrado en lóbulo inferior derecho, tratada con buena evolución. [N002]

### Información faltante
No se detectaron datos faltantes.

### Revisión del profesional
{revision}"""


def _borrador(state, cuerpo, review=None):
    with patch.object(llm, "disponible", return_value=True), \
         patch.object(llm, "invocar", return_value=cuerpo) as invocar, \
         patch.object(llm, "modelo_nombre", return_value="simulado"):
        return nota.generar_borrador(state, review), invocar


def test_nota_de_preconsulta():
    with TemporaryDirectory() as temp_dir, patch.object(database, "DB_PATH", Path(temp_dir) / "notes.sqlite3"):
        nodes.reset_retriever()
        try:
            state = _consulta()
            skill = skills.cargar(nota.SKILL)
            assert skill.meta["secciones"].split(" | ")[-1] == "Revisión del profesional"

            # Borrador: la skill va como mensaje de sistema y el prompt lleva la evidencia y la revisión.
            review = {"estado": nota.INCORRECTA, "comentario": "La Rx no muestra infiltrado"}
            cuerpo = _cuerpo(state, 'El profesional marcó la predicción como incorrecta: "La Rx no muestra infiltrado".')
            bor, invocar = _borrador(state, cuerpo, review)
            assert invocar.call_args.kwargs["sistema"] == skill.instrucciones
            prompt = invocar.call_args.args[0]
            assert "[N002]" in prompt and "La Rx no muestra infiltrado" in prompt and "Marta Quiroga" not in prompt
            assert bor["verificacion"]["ok"], bor["verificacion"]
            assert bor["generador"] == "llm:simulado · skill nota-clinica-consulta v1"

            # La verificación detecta lo que la skill pide y se puede comprobar.
            sin_revision = nota.verificar(_cuerpo(state), state, review)
            assert not sin_revision["revision_del_profesional"]
            otra_prob = nota.verificar(_cuerpo(state).replace(nodes._bloques(state)["prob"], "0.12"), state, None)
            assert not otra_prob["probabilidad_reproducida"]
            con_nombre = nota.verificar(_cuerpo(state).replace("Tos y fiebre.", "Marta Quiroga refiere tos."), state, None)
            assert not con_nombre["sin_datos_del_encabezado"]
            cita_ajena = nota.verificar(_cuerpo(state) + " [N011]", state, None)
            assert not cita_ajena["citas_solo_notas_recuperadas_del_paciente"]
            assert nota.verificar(_cuerpo(state), state, None)["ok"]

            # El profesional edita y guarda: encabezado armado por código + cuerpo editado, una sola nota.
            editado = cuerpo + " Se solicita revisar la placa."
            nota_id = nota.guardar(state, bor, editado)
            guardada = database.list_notes("P001").set_index("nota_id").loc[nota_id]
            assert guardada["texto"].startswith("## Nota de preconsulta") and "Marta Quiroga (P001)" in guardada["texto"]
            assert guardada["texto"].endswith("Se solicita revisar la placa.")
            assert guardada["generador"].endswith("· editada por el profesional") and guardada["tipo"] == "consulta"
            try:
                nota.guardar(state, bor, cuerpo)
            except nota.NotaError as exc:
                assert "ya tiene una nota" in str(exc)
            else:
                raise AssertionError("Una consulta admite una sola nota")

            # Sin LLM no hay borrador.
            with patch.object(llm, "disponible", return_value=False):
                try:
                    nota.generar_borrador(state)
                except nota.NotaError as exc:
                    assert "LLM_API_KEY" in str(exc)
                else:
                    raise AssertionError("El borrador requiere LLM")

            # Sugerencia de documentar: es una regla sobre la predicción, la revisión y el agente.
            assert nota.motivos_para_documentar({**state, "probabilidad": 0.2}) == []
            motivos = nota.motivos_para_documentar(
                {**state, "rag": {"agente": {"decidio": True, "descartadas": [{"nota_id": "N023"}],
                                             "pertinentes": [{"nota_id": "N020", "origen": "historia"}]}}}, review)
            assert len(motivos) == 4 and "N020" in motivos[2] and "N023" in motivos[3]
        finally:
            nodes.reset_retriever()


if __name__ == "__main__":
    test_nota_de_preconsulta()
    print("tests de LLM OK")
