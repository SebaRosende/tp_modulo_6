"""Tests for LLM-generated consultation notes without making external API calls."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import database, llm, nodes


def _consultation_state():
    state = {
        "paciente_id": "P001",
        "datos": {
            "edad": 72, "sexo": "F", "temperatura": 38.6, "spo2": 91, "fr": 24, "fc": 100,
            "tos_productiva": True, "disnea": True, "dolor_pleuritico": False, "epoc": True,
        },
        "extra": {"motivo": "Tos y fiebre"},
        "correcciones": [],
        "usar_llm": False,
    }
    state.update(nodes.validar(state))
    state.update(nodes.predecir(state))
    state.update(nodes.recuperar(state))
    state.update(nodes.resumir(state))
    state.update(nodes.verificar(state))
    return state


def test_generated_note_uses_context_and_rejects_unverified_output():
    with TemporaryDirectory() as temp_dir, patch.object(database, "DB_PATH", Path(temp_dir) / "notes.sqlite3"):
        nodes.reset_retriever()
        try:
            state = _consultation_state()
            candidate = state["respuesta"]
            review = {"estado": "Revisado", "comentario": "Controlado", "resumen_editado": None}
            with patch.object(llm, "disponible", return_value=True), patch.object(
                llm, "invocar", return_value=candidate
            ) as invoke:
                note, generator = llm.generar_nota_consulta(state, review)
            assert note == candidate
            assert generator.startswith("llm:")
            prompt = invoke.call_args.args[0]
            assert "P001" in prompt and "N002" in prompt and "Controlado" in prompt

            with patch.object(llm, "disponible", return_value=True), patch.object(
                llm, "invocar", return_value="La clase es negativo y no hay información faltante."
            ):
                try:
                    llm.generar_nota_consulta(state, review)
                except llm.NoteGenerationError:
                    pass
                else:
                    raise AssertionError("A note that fails verification must not be accepted")

            with patch.object(llm, "disponible", return_value=False):
                try:
                    llm.generar_nota_consulta(state, review)
                except llm.NoteGenerationError as exc:
                    assert "LLM_API_KEY" in str(exc)
                else:
                    raise AssertionError("Finalization must require an available LLM")
        finally:
            nodes.reset_retriever()


if __name__ == "__main__":
    test_generated_note_uses_context_and_rejects_unverified_output()
    print("tests de LLM OK")
