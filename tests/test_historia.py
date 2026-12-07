"""Resumen de historia clínica: tool de historia completa, skill de formato y verificador, sin llamadas externas."""
import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import database, herramientas, historia, llm, skills

CUERPO_P001 = """### Síntesis
EPOC con antecedente de neumonía adquirida en la comunidad tratada con buena evolución; además, hipertensión arterial en control. [N002] [N001]

### Antecedentes respiratorios
14/09/2023: EPOC GOLD II en ex tabaquista, con obstrucción moderada en la espirometría y broncodilatador de acción prolongada. [N001]

12/03/2024: Neumonía adquirida en la comunidad con infiltrado en lóbulo inferior derecho, tratada con amoxicilina-clavulánico por 7 días y buena evolución. [N002]

20/04/2025: Se aplica vacuna antigripal y queda pendiente el esquema antineumocócico por EPOC. [N003]

30/06/2025: Espirometría de control estable, sin exacerbaciones en el último año; hipertensión arterial sin cambios. [N004]

### Otros antecedentes
Sin otros antecedentes registrados."""


def _generar(cuerpo):
    with patch.object(llm, "disponible", return_value=True), \
         patch.object(llm, "invocar", return_value=cuerpo) as invocar:
        r = historia.resumir_historia("P001", hoy=datetime.date(2026, 12, 7))
    return r, invocar


def _rechaza(cuerpo, chequeo):
    try:
        _generar(cuerpo)
    except historia.HistoriaError as exc:
        assert chequeo in str(exc), str(exc)
    else:
        raise AssertionError(f"Se esperaba que fallara {chequeo}")


def test_resumen_de_historia():
    with TemporaryDirectory() as temp_dir, patch.object(database, "DB_PATH", Path(temp_dir) / "test.sqlite3"):
        # Tool de historia completa: misma función SQL, todas las notas del paciente, orden cronológico ascendente.
        with patch.object(database, "list_notes", wraps=database.list_notes) as spy:
            h = herramientas.obtener_historia_clinica("P001")
        spy.assert_called_once_with("P001")
        assert h["paciente"]["nombre"] == "Marta Quiroga"
        assert [n["nota_id"] for n in h["notas"]] == ["N001", "N002", "N003", "N004"]
        assert {n["origen"] for n in h["notas"]} == {herramientas.ORIGEN_REGISTRO}
        assert database.get_patient("P999") is None

        tool = next(t for t in herramientas.tools_para("P004") if t.name == "obtener_historia_clinica")
        assert tool.args == {}
        assert [n["nota_id"] for n in tool.invoke({})["notas"]] == ["N011", "N012", "N013"]

        # La skill se carga desde markdown y define secciones y límites que usa el verificador.
        skill = skills.cargar(historia.SKILL)
        assert skill.nombre == "resumen-historia-clinica"
        assert skill.meta["secciones"].split(" | ")[0] == "Síntesis"
        assert "Antecedentes respiratorios" in skill.instrucciones and "{nombre}" in skill.recurso("encabezado.md")

        # Resumen válido: encabezado armado por código + cuerpo del LLM; la skill va como mensaje de sistema.
        r, invocar = _generar(CUERPO_P001)
        assert r["verificacion"]["ok"]
        assert r["texto"].startswith("## Resumen de historia clínica")
        assert "07/12/2026" in r["encabezado"] and "Marta Quiroga (P001)" in r["encabezado"]
        assert "Femenino" in r["encabezado"] and "72 años" in r["encabezado"]
        assert "desde 14/09/2023 hasta 30/06/2025" in r["encabezado"]
        assert f"skill resumen-historia-clinica v{skill.version}" in r["generador"]
        prompt, sistema = invocar.call_args.args[0], invocar.call_args.kwargs["sistema"]
        assert sistema == skill.instrucciones
        assert all(f"N00{i}" in prompt for i in range(1, 5)) and "N011" not in prompt

        # Párrafos separados con un solo salto de línea y espacios finales (así responde gpt-oss-120b): se normalizan,
        # se verifican párrafo por párrafo y se muestran igual que el formato pedido.
        pegado = CUERPO_P001.replace("[N001]\n\n", "[N001]  \n").replace("[N002]\n\n", "[N002]  \n")
        r2, _ = _generar(pegado)
        assert r2["verificacion"]["ok"] and r2["cuerpo"] == CUERPO_P001.replace("### Síntesis\n", "### Síntesis\n\n") \
            .replace("respiratorios\n", "respiratorios\n\n").replace("Otros antecedentes\n", "Otros antecedentes\n\n")

        # El verificador rechaza resúmenes que no siguen la skill.
        _rechaza(CUERPO_P001.replace("[N003]", ""), "todas_las_notas_citadas")
        _rechaza(CUERPO_P001.replace("[N003]", "[N003] [N011]"), "citas_del_paciente")
        _rechaza(CUERPO_P001.replace("### Otros antecedentes\nSin otros antecedentes registrados.", ""),
                 "secciones_en_orden")
        p1, p2 = (next(l for l in CUERPO_P001.splitlines() if l.startswith(f)) for f in ("14/09/2023", "12/03/2024"))
        _rechaza(CUERPO_P001.replace(f"{p1}\n\n{p2}", f"{p2}\n\n{p1}"), "orden_cronologico")
        _rechaza(CUERPO_P001.replace("hipertensión arterial sin cambios.", "hipertensión " + "muy " * 60 + "estable."),
                 "largo_de_parrafos")
        _rechaza("# Resumen de Marta Quiroga\n" + CUERPO_P001, "sin_datos_del_encabezado")

        # Sin LLM no se genera nada.
        with patch.object(llm, "disponible", return_value=False):
            try:
                historia.resumir_historia("P001")
            except historia.HistoriaError as exc:
                assert "LLM_API_KEY" in str(exc)
            else:
                raise AssertionError("El resumen requiere LLM")

        # Una nota generada por LLM al cerrar una consulta aparece en la historia marcada como consulta previa.
        cid = database.save_consultation({"paciente_id": "P001", "ruta": "predecir", "probabilidad": 0.9,
                                          "clase": "positivo", "respuesta": "r", "verificacion": {}})
        database.finalize_consultation(cid, "2026-12-01T10:00:00", "Consulta por tos y fiebre.", "llm:test")
        ultima = herramientas.obtener_historia_clinica("P001")["notas"][-1]
        assert ultima["nota_id"] == f"N{1_000_000 + cid:07d}" and ultima["origen"] == herramientas.ORIGEN_LLM


if __name__ == "__main__":
    test_resumen_de_historia()
    print("tests de resumen de historia OK")
