"""SQLite repository seeding and consultation lifecycle tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import database


def test_seeded_registry_and_consultation_lifecycle():
    with TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir) / "test.sqlite3"
        with patch.object(database, "DB_PATH", db_path):
            patients = database.list_patients()
            notes = database.list_notes("P001")
            assert len(patients) == 7
            assert patients.loc[patients["paciente_id"] == "P001", "nombre"].item() == "Marta Quiroga"
            assert set(notes["nota_id"]) == {"N001", "N002", "N003", "N004"}

            consultation_id = database.save_consultation({
                "paciente_id": "P001",
                "ruta": "predecir",
                "datos": {"edad": 72, "sexo": "F", "temperatura": 38.6},
                "extra": {"motivo": "Tos y fiebre"},
                "correcciones": [{"campo": "temperatura", "valor": 38.6}],
                "probabilidad": 0.91,
                "clase": "positivo",
                "rag": {"consulta": "neumonía"},
                "notas": [{"nota_id": "N002", "score": 0.8}],
                "notas_descartadas": [{"nota_id": "N001", "score": 0.02}],
                "respuesta": "Resumen de prueba",
                "generador": "plantilla",
                "verificacion": {"ok": True},
                "usar_llm": False,
            })
            database.save_review(consultation_id, {
                "estado": "Revisado por el profesional",
                "comentario": None,
                "resumen_editado": None,
                "ts": "2026-12-03T17:00:00",
            })
            database.finalize_consultation(
                consultation_id,
                "2026-12-03T17:05:00",
                "Nota clínica redactada y verificada por LLM",
                "llm:test-model",
            )

            saved = database.list_consultations("P001")[0]
            assert saved["consulta_id"] == consultation_id
            assert saved["estado"] == "finalizada"
            assert saved["datos"] == {"edad": 72, "sexo": "F", "temperatura": 38.6}
            assert saved["notas"][0]["nota_id"] == "N002"
            assert saved["notas_descartadas"] == [{"nota_id": "N001", "score": 0.02}]
            assert database.list_reviews(consultation_id)[0]["estado"] == "Revisado por el profesional"
            patient_notes = database.list_notes("P001")
            assert len(patient_notes) == 5
            generated = patient_notes[patient_notes["consulta_id"] == consultation_id].iloc[0]
            assert generated["nota_id"] == f"N{1_000_000 + consultation_id:07d}"
            assert generated["tipo"] == "consulta"
            assert generated["texto"] == "Nota clínica redactada y verificada por LLM"
            assert generated["generador"] == "llm:test-model"

            # Una sola nota por consulta.
            try:
                database.save_consultation_note(consultation_id, "2026-12-03T17:06:00", "Otra", "llm:test-model")
            except ValueError as exc:
                assert "ya tiene una nota" in str(exc)
            else:
                raise AssertionError("Una consulta admite una sola nota")

            # Cerrar una consulta no genera ni guarda nota.
            otra = database.save_consultation({**database.list_consultations("P001")[0], "ruta": "predecir",
                                               "paciente_id": "P001", "rag": {}, "notas": [], "notas_descartadas": []})
            database.close_consultation(otra, "2026-12-03T18:00:00")
            assert database.list_consultations("P001")[0]["estado"] == "finalizada"
            assert len(database.list_notes("P001")) == 5


if __name__ == "__main__":
    test_seeded_registry_and_consultation_lifecycle()
    print("tests de SQLite OK")
