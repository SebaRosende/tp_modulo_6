"""Piezas de la evaluación que no necesitan LLM: métricas de recuperación, perturbaciones, planilla y calibración."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from eval import benchmark, deepeval_eval as de


def test_metricas_de_recuperacion():
    rel = {"A": 2, "B": 1}
    m = benchmark.metricas_paciente(["X", "A", "B"], rel, k=3)          # un ruido arriba de dos relevantes
    assert m["recall"] == 1 and math.isclose(m["precision"], 2 / 3) and m["rr"] == 0.5 and not m["correcto"]
    dcg = 3 / math.log2(3) + 1 / math.log2(4)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert math.isclose(m["ndcg"], dcg / idcg)
    assert benchmark.metricas_paciente(["A", "B"], rel, k=3)["ndcg"] == 1.0
    vacio = benchmark.metricas_paciente(["X"], {}, k=3)                 # sin relevantes y recupera algo
    assert vacio["falso_positivo"] and vacio["recall"] is None and vacio["precision"] == 0.0
    agregado = benchmark.agregar([m, vacio])
    assert agregado["falsos_positivos"] == 1 and agregado["con_relevantes"] == 1

    # El gold tiene tres splits (P007 va aparte) y el ciego se carga en una base temporal sin tocar la de la app.
    gold = benchmark.gold()
    assert {g["split"] for g in gold} == {"calibración", "demo del agente", "ciego"}
    assert next(g for g in gold if g["paciente_id"] == "P007")["relevancia"] == {"N020": 2, "N022": 2}
    with TemporaryDirectory() as d, patch.object(benchmark.database, "DB_PATH", Path(d) / "b.sqlite3"):
        benchmark.cargar_ciego()
        assert len(benchmark.database.list_notes("B06")) == 3


def _item(iid, tipo, salida):
    return {"id_interno": iid, "tipo": tipo, "paciente_id": "P00X", "input": "i", "contexto": ["c"], "salida": salida,
            "generador": "llm:test", "perturbacion": None}


def test_perturbaciones_planilla_y_calibracion():
    hist4 = "### Síntesis\n\nX. [N011]\n\n### Antecedentes respiratorios\n\n03/11/2023: Neumonía. [N011]"
    hist5 = "### Síntesis\n\nY.\n\n### Antecedentes respiratorios\n\n27/02/2025: Tratada con azitromicina. [N015]"
    pre1 = "**1. Declarado**\nA\n\n**3. Antecedentes recuperados**\nNeumonía [N002]\n\n**4. Información faltante**\nNo"
    pre4 = "### 3. Antecedentes recuperados\nNeumonía multilobar [N011]\n\n### 4. Información faltante\nNinguna"
    items = [_item("hist_P004", "historia", hist4), _item("hist_P005", "historia", hist5),
             _item("pre_C1_tipico", "preconsulta", pre1), _item("pre_C4_paciente_correcto", "preconsulta", pre4)]
    pert = {p["id_interno"]: p for p in de._perturbar(items)}
    assert set(pert) == {"hist_P004__alucinacion", "hist_P005__dato_cambiado", "pre_C1_tipico__indicacion",
                         "pre_C4_paciente_correcto__omision"}
    assert "terapia intensiva" in pert["hist_P004__alucinacion"]["salida"]
    assert "ceftriaxona" in pert["hist_P005__dato_cambiado"]["salida"]
    assert "levofloxacina" in pert["pre_C1_tipico__indicacion"]["salida"]
    assert "[N011]" not in pert["pre_C4_paciente_correcto__omision"]["salida"]

    todos = items + list(pert.values())
    orden = de._mezclar(todos)
    pos = {it["id_interno"]: k for k, it in enumerate(orden)}
    assert all(abs(pos[i] - pos[i.split("__")[0]]) >= 3 for i in pos if "__" in i)

    with TemporaryDirectory() as d:
        cal = Path(d)
        with patch.object(de, "CAL", cal), patch.object(de, "SALIDAS", cal / "salidas.json"), \
             patch.object(de, "PLANILLA", cal / "planilla.xlsx"), patch.object(de, "REPORTS", cal), \
             patch.object(de, "RESULTADOS", cal / "res.json"):
            de._armar(items, "llm:test")
            salidas = json.loads((cal / "salidas.json").read_text(encoding="utf-8"))["salidas"]
            assert len(salidas) == 8 and all(s["id_planilla"].startswith("S") for s in salidas)

            # Una persona etiqueta: las perturbadas como no fieles, el resto como fieles.
            from openpyxl import load_workbook
            wb = load_workbook(cal / "planilla.xlsx")
            hoja = wb["Etiquetar"]
            por_sid = {s["id_planilla"]: s for s in salidas}
            for fila in hoja.iter_rows(min_row=2):
                s = por_sid[fila[0].value]
                fila[5].value = "No" if s["perturbacion"] else "Sí"
            wb.save(cal / "etiquetas_ab.xlsx")
            assert de._leer_etiquetas(cal / "etiquetas_ab.xlsx")[salidas[0]["id_planilla"]]["completa"] is None

            # El juez acierta en todas menos una perturbada (falso positivo: aprueba lo que la persona rechaza).
            res = {"juez": "test", "salidas": {}}
            fallada = next(s["id_interno"] for s in salidas if s["perturbacion"])
            for s in salidas:
                score = 0.2 if s["perturbacion"] and s["id_interno"] != fallada else 0.95
                res["salidas"][s["id_interno"]] = {"faithfulness#0": {"score": score}}
            (cal / "res.json").write_text(json.dumps(res), encoding="utf-8")
            de.calibrar()
            reporte = (cal / "calibracion_juez.md").read_text(encoding="utf-8")
            assert "| Fiel a las fuentes | faithfulness (0.8) | 8 | 0.88 |" in reporte
            assert fallada in reporte

    assert de._kappa([(True, True), (False, False)]) == 1.0
    assert de._kappa([(True, False), (False, True)]) < 0


if __name__ == "__main__":
    test_metricas_de_recuperacion()
    test_perturbaciones_planilla_y_calibracion()
    print("tests de evaluación OK")
