"""Tool de recuperación: SQL filtrado por paciente, índice sobre esas notas y consulta fija de neumonía."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import database, herramientas, rag


def test_tool_recuperacion_por_paciente():
    with TemporaryDirectory() as temp_dir, patch.object(database, "DB_PATH", Path(temp_dir) / "test.sqlite3"):
        # 1) Solo se piden a la base las notas del paciente (nunca la tabla completa).
        with patch.object(database, "list_notes", wraps=database.list_notes) as spy:
            r = rag.recuperar_notas_paciente("P001")
        spy.assert_called_once_with("P001")
        assert r["indexadas"] == 4
        assert [n["nota_id"] for n in r["recuperadas"]] == ["N002"]
        assert {n["paciente_id"] for n in r["recuperadas"] + r["descartadas"]} == {"P001"}
        assert r["consulta"] == rag.CONSULTA_BASE

        # Mismo resultado que el gold set de eval/retrieval_gold.json con el índice por paciente.
        esperado = {"P001": ["N002"], "P002": [], "P003": [], "P004": ["N011"], "P005": ["N015"], "P006": []}
        for pid, ids in esperado.items():
            assert [n["nota_id"] for n in rag.NotasRetriever().buscar(pid)] == ids, pid

        # Paciente sin notas: no falla, no recupera nada.
        vacio = rag.recuperar_notas_paciente("P999")
        assert vacio["indexadas"] == 0 and vacio["recuperadas"] == []

        # 2) Una nota nueva del paciente se ve en la búsqueda siguiente sin reconstruir ningún índice.
        retriever = rag.NotasRetriever()
        cid = database.save_consultation({"paciente_id": "P003", "ruta": "predecir", "probabilidad": 0.8,
                                          "clase": "positivo", "respuesta": "r", "verificacion": {}})
        database.finalize_consultation(cid, "2026-12-04T06:00:00",
                                       "Neumonía con infiltrado pulmonar; se indica antibiótico.", "llm:test")
        assert [n["nota_id"] for n in retriever.buscar("P003")] == [f"N{1_000_000 + cid:07d}"]

        # La misma búsqueda expuesta como tool de LangChain fijada al paciente: el LLM no le pasa argumentos.
        tool = next(t for t in herramientas.tools_para("P004") if t.name == "buscar_antecedentes_neumonia")
        assert tool.args == {}
        assert [n["nota_id"] for n in tool.invoke({})["notas"]] == ["N011"]


if __name__ == "__main__":
    test_tool_recuperacion_por_paciente()
    print("tests de la tool de recuperación OK")
