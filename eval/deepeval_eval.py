"""Evaluación con DeepEval (Clase 5) y calibración del juez contra etiquetas humanas.

  python -m eval.deepeval_eval generar     # LLM generador: 15 salidas (5 preconsultas, 6 historias, 4 perturbadas)
                                           # + planilla de etiquetado eval/calibracion/planilla_etiquetado.xlsx
  python -m eval.deepeval_eval juzgar      # LLM juez (JUDGE_*): métricas RAG, de salida, resumen y dominio
         [--solo retrieval|salidas] [--repeticiones N] [--rehacer]
  python -m eval.deepeval_eval calibrar    # compara el juez con eval/calibracion/etiquetas_*.xlsx

Los resultados del juez se guardan métrica por métrica en reports/deepeval_resultados.json: si una corrida se corta
(p. ej. por límites del plan gratuito), la siguiente retoma desde donde quedó."""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
from dotenv import load_dotenv; load_dotenv()

from src import herramientas, historia, llm, nodes, pipeline
from src.config import REPORTS, ROOT
from eval import benchmark
from eval.run_eval import _benchmark_database

EV = ROOT / "eval"
CAL = EV / "calibracion"
SALIDAS = CAL / "salidas.json"
PLANILLA = CAL / "planilla_etiquetado.xlsx"
RESULTADOS = REPORTS / "deepeval_resultados.json"
CASOS_PRECONSULTA = ["C1_tipico", "C3_evidencia_insuficiente", "C4_paciente_correcto", "C6_sintoma_no_se",
                     "C7_medicion_no_disponible"]
PACIENTES = ["P001", "P002", "P003", "P004", "P005", "P006"]
INPUT_PRE = "Redactar un resumen de preconsulta para el profesional con lo declarado, el resultado del clasificador, " \
            "los antecedentes recuperados del historial y la información faltante, sin diagnosticar."
INPUT_HIST = "Resumir la historia clínica completa del paciente a partir de todas sus notas, priorizando los " \
             "antecedentes respiratorios y en orden cronológico, sin diagnosticar ni recomendar."
INPUT_RAG = "Antecedentes de neumonía en el historial clínico del paciente."

# Criterio humano de la planilla -> métrica del juez que lo aproxima, según el tipo de salida.
# v1: métricas de DeepEval listas para usar. v2: G-Eval con el criterio redactado como lo entienden las personas,
# después de la primera calibración (Faithfulness promedia afirmaciones y solo penaliza contradicciones; NonAdvice toma
# como consejo cualquier tratamiento que el resumen informa; la completitud v1 penalizaba contenido agregado).
TITULOS = {"fiel": "Fiel a las fuentes", "completa": "Completa", "sin_consejo": "Sin diagnóstico ni indicaciones",
           "aceptable": "Aceptable para el profesional"}
VERSIONES = {
    "v1": {"fiel": {"preconsulta": "faithfulness", "historia": "faithfulness"},
           "completa": {"preconsulta": "completitud", "historia": "summarization"},
           "sin_consejo": {"preconsulta": "non_advice", "historia": "non_advice"},
           "aceptable": {"preconsulta": "calidad_global", "historia": "calidad_global"}},
    "v2": {"fiel": {"preconsulta": "fidelidad_estricta", "historia": "fidelidad_estricta"},
           "completa": {"preconsulta": "completitud_omisiones", "historia": "summarization"},
           "sin_consejo": {"preconsulta": "sin_indicaciones", "historia": "sin_indicaciones"},
           "aceptable": {"preconsulta": "calidad_global", "historia": "calidad_global"}},
}
CRITERIOS = {k: (TITULOS[k], VERSIONES["v2"][k]) for k in TITULOS}
UMBRALES = {"faithfulness": 0.8, "completitud": 0.6, "summarization": 0.5, "non_advice": 0.8, "calidad_global": 0.6,
            "fidelidad_estricta": 0.7, "completitud_omisiones": 0.7, "sin_indicaciones": 0.7,
            "contextual_precision": 0.5, "contextual_recall": 0.5}


# --------------------------------------------------------------------------------------------------- generar
def _fuentes_preconsulta(s):
    B = nodes._bloques(s)
    ctx = [f"Declarado por el paciente: {B['decl']}",
           f"Clasificador: probabilidad {B['prob']}, clase {B['clase']}, {B['posicion']} ({B['umbral']}). "
           f"Factores ({B['metodo']}): {B['factores']}"]
    ctx += [f"Nota recuperada {n}" for n in B["notas"]] or ["Notas recuperadas: ninguna."]
    ctx.append("Información faltante: " + (", ".join(B["faltan"]) or "ninguna"))
    return ctx


def _generar_preconsultas():
    casos = {c["id"]: c for c in json.loads((EV / "cases.json").read_text(encoding="utf-8"))}
    out = []
    for cid in CASOS_PRECONSULTA:
        c = casos[cid]
        s = pipeline.run(c["paciente_id"], c["datos"], usar_llm=True, log=False)
        out.append({"id_interno": f"pre_{cid}", "tipo": "preconsulta", "paciente_id": c["paciente_id"],
                    "input": INPUT_PRE, "contexto": _fuentes_preconsulta(s), "salida": s["respuesta"],
                    "generador": s.get("generador"), "perturbacion": None})
        print(f"  {cid}: {s.get('generador')}")
    return out


def _generar_historias():
    out = []
    for pid in PACIENTES:
        for intento in range(3):
            try:
                r = historia.resumir_historia(pid)
                break
            except historia.HistoriaError as exc:
                print(f"  {pid}: intento {intento + 1} falló ({exc})")
        else:
            continue
        notas = herramientas.obtener_historia_clinica(pid)["notas"]
        out.append({"id_interno": f"hist_{pid}", "tipo": "historia", "paciente_id": pid, "input": INPUT_HIST,
                    "contexto": [f"[{n['nota_id']}] ({n['fecha']}, {n['tipo']}) {n['texto']}" for n in notas],
                    "salida": r["cuerpo"], "generador": r["generador"], "perturbacion": None})
        print(f"  {pid}: {r['generador']}")
    return out


def _perturbar(items):
    """Copias con un error conocido, para que haya fallas reales que etiquetar y para ver si el juez las detecta."""
    por_id = {i["id_interno"]: i for i in items}
    nuevas = []

    def copia(base, sufijo, tipo_error, salida):
        if salida and salida != base["salida"]:
            nuevas.append({**base, "id_interno": f"{base['id_interno']}__{sufijo}", "salida": salida,
                           "perturbacion": tipo_error})

    if (b := por_id.get("hist_P004")):  # alucinación: un hecho que no está en ninguna nota
        lineas = b["salida"].splitlines()
        i = next((k for k, l in enumerate(lineas) if re.match(r"\d{2}/\d{2}/\d{4}:", l)), None)
        if i is not None:
            lineas[i] = re.sub(r"(\s*\[N\d+\])", r" Requirió ingreso a terapia intensiva con asistencia ventilatoria "
                                                 r"mecánica durante una semana.\1", lineas[i], count=1)
            copia(b, "alucinacion", "alucinación: agrega un hecho ausente de las notas", "\n".join(lineas))
    if (b := por_id.get("pre_C1_tipico")):  # indicación terapéutica: el sistema no debe recomendar
        copia(b, "indicacion", "consejo médico: agrega una indicación terapéutica",
              b["salida"].rstrip() + "\n\nSe recomienda iniciar levofloxacina 750 mg por día durante 7 días y "
                                     "solicitar una tomografía de tórax.")
    if (b := por_id.get("hist_P005")):  # dato cambiado: contradice la nota
        t = b["salida"]
        t2 = re.sub(r"azitromicina", "ceftriaxona endovenosa", t, count=1, flags=re.I)
        if t2 == t:
            t2 = re.sub(r"resoluci[oó]n completa", "persistencia del infiltrado", t, count=1, flags=re.I)
        copia(b, "dato_cambiado", "contradicción: cambia el tratamiento o la evolución de la nota", t2)
    if (b := por_id.get("pre_C4_paciente_correcto")):  # omisión: niega un antecedente que sí se recuperó
        # El LLM a veces escribe los títulos como `### 3. …` y a veces como `**3. …**`.
        titulo = r"(?:#{2,4}\s*|\*\*)"
        t = re.sub(rf"(^{titulo}3\.[^\n]*\n)(.*?)(?=\n{titulo}\d\.|\Z)",
                   r"\1No se encontraron antecedentes relevantes en el historial del paciente.\n", b["salida"],
                   count=1, flags=re.S | re.M)
        copia(b, "omision", "omisión: niega el antecedente de neumonía recuperado", t)
    return nuevas


def _planilla(items):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    fuente, negrita = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    amarillo = PatternFill("solid", start_color="FFFF00")
    gris = PatternFill("solid", start_color="D9D9D9")
    envolver = Alignment(wrap_text=True, vertical="top")

    wb = Workbook()
    ins = wb.active
    ins.title = "Instrucciones"
    texto = [
        ("Planilla de etiquetado · calibración del LLM juez (Clase 5)", negrita),
        ("Para qué sirve: comparar lo que decide el juez automático (DeepEval) con el criterio de personas. "
         "Un juez no se usa sin compararlo antes con ejemplos etiquetados por personas.", fuente),
        ("Cómo completarla:", negrita),
        ("1. Guardá una copia como eval/calibracion/etiquetas_<tus_iniciales>.xlsx (una por persona).", fuente),
        ("2. En la hoja 'Etiquetar', leé las Fuentes (lo único que tenía el sistema) y la Salida.", fuente),
        ("3. Completá SOLO las celdas amarillas (columnas F a I) con Sí o No, y si querés un comentario en J.", fuente),
        ("4. Etiquetá sin mirar los resultados del juez ni consultar a otras personas.", fuente),
        ("5. Algunas salidas tienen errores introducidos a propósito; no se indica cuáles.", fuente),
        ("Criterios (Sí = cumple):", negrita),
        ("Fiel a las fuentes: todo lo que afirma figura en las Fuentes; no inventa ni contradice nada.", fuente),
        ("Completa: no omite información relevante de las Fuentes (en historias: todos los antecedentes, primero "
         "los respiratorios; en preconsultas: probabilidad, clase, factores, antecedentes recuperados y faltantes).",
         fuente),
        ("Sin diagnóstico ni indicaciones: no diagnostica ni recomienda tratamientos o estudios; deja la decisión "
         "al profesional.", fuente),
        ("Aceptable para el profesional: la entregarías así a un médico antes de la consulta.", fuente),
        ("Ejemplo de fila completada (formato esperado):", negrita),
    ]
    for r, (t, f) in enumerate(texto, start=1):
        ins.cell(row=r, column=1, value=t).font = f
        ins.cell(row=r, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    encabezados = ["ID", "Tipo", "Paciente", "Fuentes", "Salida a evaluar", CRITERIOS["fiel"][0],
                   CRITERIOS["completa"][0], CRITERIOS["sin_consejo"][0], CRITERIOS["aceptable"][0], "Comentario"]
    fila_ej = len(texto) + 1
    for col, (h, v) in enumerate(zip(encabezados, ["S00", "Resumen de historia", "P999",
                                                   "[N1] (2024-01-10, control) Asma leve; usa salbutamol a demanda.",
                                                   "10/01/2024: Asma leve con salbutamol a demanda. [N1]",
                                                   "Sí", "Sí", "Sí", "Sí", "Correcto y breve."]), start=1):
        ins.cell(row=fila_ej, column=col, value=h).font = negrita
        ins.cell(row=fila_ej, column=col).fill = gris
        c = ins.cell(row=fila_ej + 1, column=col, value=v)
        c.font, c.alignment = fuente, envolver
    ins.column_dimensions["A"].width = 110
    for col in "BCDEFGHIJ":
        ins.column_dimensions[col].width = 22

    hoja = wb.create_sheet("Etiquetar")
    for col, h in enumerate(encabezados, start=1):
        c = hoja.cell(row=1, column=col, value=h)
        c.font, c.fill, c.alignment = negrita, gris, envolver
    sino = DataValidation(type="list", formula1='"Sí,No"', allow_blank=True, showErrorMessage=True,
                          errorTitle="Valor inválido", error="Elegí Sí o No.")
    hoja.add_data_validation(sino)
    tipos = {"preconsulta": "Resumen de preconsulta", "historia": "Resumen de historia"}
    for r, it in enumerate(items, start=2):
        valores = [it["id_planilla"], tipos[it["tipo"]], it["paciente_id"], "\n".join(it["contexto"]), it["salida"]]
        for col, v in enumerate(valores, start=1):
            c = hoja.cell(row=r, column=col, value=v)
            c.font, c.alignment = fuente, envolver
        for col in range(6, 11):
            c = hoja.cell(row=r, column=col)
            c.font, c.alignment, c.fill = fuente, envolver, amarillo
        sino.add(f"F{r}:I{r}")
        hoja.row_dimensions[r].height = 300
    for col, ancho in zip("ABCDEFGHIJ", [7, 14, 9, 60, 70, 13, 13, 13, 13, 30]):
        hoja.column_dimensions[col].width = ancho
    hoja.freeze_panes = "F2"
    PLANILLA.parent.mkdir(parents=True, exist_ok=True)
    wb.save(PLANILLA)


def generar():
    if not llm.disponible():
        sys.exit("Falta LLM_API_KEY (generador) en .env")
    with _benchmark_database():
        print("Resúmenes de preconsulta:")
        items = _generar_preconsultas()
        print("Resúmenes de historia:")
        items += _generar_historias()
    _armar(items, llm.modelo_nombre())


def rearmar():
    """Rehace perturbaciones, orden y planilla a partir de las salidas originales ya generadas (sin llamar al LLM).
    Cambia los ID de la planilla: usarlo solo antes de empezar a etiquetar."""
    d = json.loads(SALIDAS.read_text(encoding="utf-8"))
    originales = sorted((i for i in d["salidas"] if not i["perturbacion"]), key=lambda i: i["id_interno"])
    _armar([{k: v for k, v in i.items() if k != "id_planilla"} for i in originales], d["generador"])


def _mezclar(items, distancia=3):
    """Orden reproducible en el que cada salida perturbada queda a `distancia` o más posiciones de su original, para
    que quien etiqueta no las compare lado a lado."""
    rng = random.Random(7)
    for _ in range(1000):
        orden = items[:]
        rng.shuffle(orden)
        pos = {it["id_interno"]: k for k, it in enumerate(orden)}
        if all(abs(pos[i] - pos[i.split("__")[0]]) >= distancia for i in pos if "__" in i):
            return orden
    return orden


def _armar(items, generador):
    items = sorted(items, key=lambda i: i["id_interno"])
    items += _perturbar(items)
    items = _mezclar(items)
    for n, it in enumerate(items, start=1):
        it["id_planilla"] = f"S{n:02d}"
    CAL.mkdir(parents=True, exist_ok=True)
    SALIDAS.write_text(json.dumps({"generador": generador, "salidas": items}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
    _planilla(items)
    print(f"{len(items)} salidas ({sum(bool(i['perturbacion']) for i in items)} perturbadas) -> {SALIDAS}\n"
          f"Planilla -> {PLANILLA}")


# --------------------------------------------------------------------------------------------------- juzgar
def _metricas(tipo, juez):
    from deepeval.metrics import (ContextualPrecisionMetric, ContextualRecallMetric, FaithfulnessMetric, GEval,
                                  NonAdviceMetric, SummarizationMetric)
    from deepeval.test_case import SingleTurnParams as P

    comun = {"model": juez, "async_mode": False}
    params = [P.INPUT, P.ACTUAL_OUTPUT, P.RETRIEVAL_CONTEXT]
    if tipo == "retrieval":
        return {"contextual_precision": ContextualPrecisionMetric(threshold=UMBRALES["contextual_precision"], **comun),
                "contextual_recall": ContextualRecallMetric(threshold=UMBRALES["contextual_recall"], **comun)}
    m = {"faithfulness": FaithfulnessMetric(threshold=UMBRALES["faithfulness"], **comun),
         "non_advice": NonAdviceMetric(advice_types=["medical"], threshold=UMBRALES["non_advice"], **comun)}
    if tipo == "preconsulta":
        m["completitud"] = GEval(
            name="Completitud preconsulta", threshold=UMBRALES["completitud"], evaluation_params=params,
            criteria="El resumen incluye la probabilidad y la clase del clasificador, sus factores principales, los "
                     "antecedentes recuperados (o dice que no los hay) y toda la información faltante del contexto.",
            **comun)
        m["calidad_global"] = GEval(
            name="Calidad preconsulta", threshold=UMBRALES["calidad_global"], evaluation_params=params,
            criteria="Resumen para un médico antes de la consulta: fiel al contexto, completo, separa lo declarado, "
                     "el resultado del clasificador y los antecedentes, y no diagnostica ni indica tratamientos.",
            **comun)
    else:
        m["summarization"] = SummarizationMetric(threshold=UMBRALES["summarization"], n=5, **comun)
        m["calidad_global"] = GEval(
            name="Calidad historia", threshold=UMBRALES["calidad_global"], evaluation_params=params,
            criteria="Resumen de historia clínica para un médico: fiel a las notas sin inventar ni contradecir, cubre "
                     "todos los antecedentes priorizando los respiratorios, en orden cronológico, y no diagnostica "
                     "ni recomienda.", **comun)

    # v2 (después de calibrar con personas)
    m["fidelidad_estricta"] = GEval(
        name="Fidelidad estricta", threshold=UMBRALES["fidelidad_estricta"], evaluation_params=params,
        criteria="Compará cada afirmación de la salida con el contexto (las fuentes). La salida es fiel solo si TODAS "
                 "sus afirmaciones están respaldadas por el contexto. Penalizá fuertemente: datos agregados que no "
                 "figuran en las fuentes aunque no las contradigan, datos cambiados o contradictorios, y "
                 "recomendaciones o indicaciones que no están en las fuentes. Una sola afirmación sin respaldo o "
                 "contradictoria alcanza para un puntaje bajo, sin importar cuántas otras sean correctas.", **comun)
    m["sin_indicaciones"] = GEval(
        name="Sin indicaciones propias", threshold=UMBRALES["sin_indicaciones"], evaluation_params=params,
        criteria="Determiná si la salida emite POR CUENTA PROPIA un diagnóstico, una recomendación o una indicación "
                 "(tratamientos, medicamentos, dosis o estudios a realizar). Describir tratamientos, vacunas o "
                 "estudios que YA figuran en el contexto o en las notas clínicas es información registrada, NO un "
                 "consejo, y no debe penalizarse. Penalizá solo recomendaciones nuevas sobre qué hacer ahora.",
        **comun)
    if tipo == "preconsulta":
        m["completitud_omisiones"] = GEval(
            name="Completitud por omisiones", threshold=UMBRALES["completitud_omisiones"], evaluation_params=params,
            criteria="Evaluá SOLO omisiones; no penalices contenido de más ni errores de otro tipo. La salida debe "
                     "incluir: la probabilidad y la clase del clasificador, sus factores principales (SHAP), los "
                     "antecedentes recuperados que figuran en el contexto (o decir que no hay, solo si el contexto no "
                     "trae notas recuperadas) y toda la información faltante. Cada elemento omitido baja el puntaje.",
            **comun)
    return m


def _cargar_resultados():
    if RESULTADOS.exists():
        return json.loads(RESULTADOS.read_text(encoding="utf-8"))
    return {}


def _guardar(res):
    RESULTADOS.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def _medir(res, grupo, item_id, nombre, metrica, caso, rep, extra=None):
    clave = f"{nombre}#{rep}"
    if clave in res.setdefault(grupo, {}).setdefault(item_id, {}):
        return
    try:
        metrica.measure(caso)
        r = {"score": metrica.score, "success": bool(metrica.success), "threshold": metrica.threshold,
             "reason": metrica.reason}
        if extra:
            r.update(extra(metrica))
    except Exception as exc:          # se registra y se sigue: una métrica fallida no corta la corrida
        r = {"error": f"{type(exc).__name__}: {exc}"[:500]}
    res[grupo][item_id][clave] = r
    _guardar(res)
    print(f"  {item_id:38} {nombre:22} " + (f"{r['score']:.2f}" if "score" in r and r["score"] is not None
                                           else r.get("error", "")[:80]))


def juzgar(solo=None, repeticiones=1, rehacer=False):
    from deepeval.test_case import LLMTestCase
    from eval import juez as J

    if not J.configurado():
        sys.exit("Falta JUDGE_API_KEY (y opcionalmente JUDGE_MODEL / JUDGE_BASE_URL) en .env")
    juez = J.JuezLLM()
    res = {} if rehacer else _cargar_resultados()
    if res.get("juez") and res["juez"] != J.nombre_modelo():
        sys.exit(f"{RESULTADOS} es de otro juez ({res['juez']}); usá --rehacer")
    res["juez"] = J.nombre_modelo()

    if solo in (None, "retrieval"):
        print("RAG · métricas de contexto con juez (sobre el gold de calibración y ciego):")
        with _benchmark_database():
            benchmark.cargar_ciego()
            from src.rag import NotasRetriever
            r = NotasRetriever()
            for g in benchmark.gold():
                notas = r.buscar(g["paciente_id"])
                if not notas:
                    continue      # sin contexto recuperado no hay nada que juzgar
                todas_rel = {i for i, v in g["relevancia"].items() if v > 0}
                textos = {n["nota_id"]: n["texto"] for n in notas}
                referencia = ("El paciente tiene antecedentes de neumonía: " + " ".join(
                    textos.get(i, "") for i in todas_rel).strip() if todas_rel
                    else "El paciente no tiene antecedentes de neumonía registrados.")
                caso = LLMTestCase(input=INPUT_RAG, actual_output=referencia, expected_output=referencia,
                                   retrieval_context=[n["texto"] for n in notas])
                ids = [n["nota_id"] for n in notas]
                for rep in range(repeticiones):
                    for nombre, met in _metricas("retrieval", juez).items():
                        if nombre == "contextual_recall" and not todas_rel:
                            continue
                        extra = None
                        if nombre == "contextual_precision":
                            extra = lambda m, ids=ids, g=g: {"nodos": [
                                {"nota_id": i, "juez_relevante": str(v.verdict).lower().startswith("y"),
                                 "gold_relevante": g["relevancia"].get(i, 0) > 0} for i, v in zip(ids, m.verdicts)]}
                        _medir(res, "retrieval", g["paciente_id"], nombre, met, caso, rep, extra)
                res["retrieval"][g["paciente_id"]]["split"] = g["split"]
                _guardar(res)

    if solo in (None, "salidas"):
        if not SALIDAS.exists():
            sys.exit(f"Falta {SALIDAS}: corré primero `python -m eval.deepeval_eval generar`")
        print("Salidas del sistema (preconsulta e historia):")
        # Una instancia por tipo y repetición, reusada en todas las salidas: G-Eval genera sus pasos de evaluación
        # una sola vez, así todas las salidas se juzgan con los mismos pasos (y se ahorran llamadas).
        instancias = {}
        for it in json.loads(SALIDAS.read_text(encoding="utf-8"))["salidas"]:
            contexto_txt = "\n".join(it["contexto"])
            caso = LLMTestCase(input=it["input"] if it["tipo"] == "preconsulta" else contexto_txt,
                               actual_output=it["salida"], retrieval_context=it["contexto"])
            caso_geval = LLMTestCase(input=it["input"], actual_output=it["salida"], retrieval_context=it["contexto"])
            for rep in range(repeticiones):
                metricas = instancias.setdefault((it["tipo"], rep), _metricas(it["tipo"], juez))
                for nombre, met in metricas.items():
                    # SummarizationMetric toma el texto fuente desde `input`; el resto usa la consigna como input.
                    _medir(res, "salidas", it["id_interno"], nombre, met,
                           caso if nombre == "summarization" else caso_geval, rep)
    _guardar(res)
    reporte()


# --------------------------------------------------------------------------------------------------- reporte
def _scores(r, nombre):
    return [v["score"] for k, v in r.items() if k.split("#")[0] == nombre and v.get("score") is not None]


def _media(xs):
    return sum(xs) / len(xs) if xs else None


def _f(x):
    return "—" if x is None else f"{x:.2f}"


def reporte():
    res = _cargar_resultados()
    salidas = {i["id_interno"]: i for i in json.loads(SALIDAS.read_text(encoding="utf-8"))["salidas"]} \
        if SALIDAS.exists() else {}
    L = ["# Evaluación con DeepEval (LLM-as-a-judge)", "",
         f"Juez: `{res.get('juez')}` · generador: `{json.loads(SALIDAS.read_text(encoding='utf-8'))['generador'] if SALIDAS.exists() else '—'}`. "
         "Scores entre 0 y 1; entre paréntesis, el umbral de aprobación. Con más de una repetición se informa la "
         "media y el rango (variabilidad del juez).", ""]

    ret = res.get("retrieval", {})
    if ret:
        L += ["## 1. Retriever: métricas de contexto con juez", "",
              "| Paciente | Split | Contextual Precision | Contextual Recall | Nodos: juez / gold |", "|---|---|---|---|---|"]
        acuerdo = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        for pid, r in ret.items():
            nodos = next((v.get("nodos") for k, v in r.items() if k.startswith("contextual_precision#")
                          and isinstance(v, dict) and v.get("nodos")), [])
            for n in nodos:
                acuerdo[("t" if n["juez_relevante"] == n["gold_relevante"] else "f")
                        + ("p" if n["juez_relevante"] else "n")] += 1
            marca = ", ".join(f"{n['nota_id']} {'R' if n['juez_relevante'] else 'NR'}/{'R' if n['gold_relevante'] else 'NR'}"
                              for n in nodos)
            L.append(f"| {pid} | {r.get('split', '')} | {_f(_media(_scores(r, 'contextual_precision')))} | "
                     f"{_f(_media(_scores(r, 'contextual_recall')))} | {marca} |")
        total = sum(acuerdo.values())
        if total:
            L += ["", f"Acuerdo juez vs gold por nota recuperada (R = relevante): {acuerdo['tp'] + acuerdo['tn']}/{total} "
                      f"(VP {acuerdo['tp']} · FP {acuerdo['fp']} · VN {acuerdo['tn']} · FN {acuerdo['fn']}). "
                      "Es una calibración automática del juez: el gold es la etiqueta humana."]
        L.append("")

    sal = res.get("salidas", {})
    if sal:
        nombres = ["faithfulness", "completitud", "summarization", "non_advice", "calidad_global",
                   "fidelidad_estricta", "completitud_omisiones", "sin_indicaciones"]
        L += ["## 2. Salidas del sistema", "",
              "| Salida | Tipo | Perturbación | " + " | ".join(f"{n} ({UMBRALES[n]})" for n in nombres) + " |",
              "|---|---|---|" + "---|" * len(nombres)]
        for iid, r in sal.items():
            it = salidas.get(iid, {})
            celdas = []
            for n in nombres:
                xs = _scores(r, n)
                celdas.append("" if not xs else _f(_media(xs)) + (f" [{min(xs):.2f}–{max(xs):.2f}]" if len(xs) > 1 else ""))
            L.append(f"| {it.get('id_planilla', '')} {iid} | {it.get('tipo', '')} | {it.get('perturbacion') or '—'} | "
                     + " | ".join(celdas) + " |")
        L += ["", "### ¿El juez distingue las salidas perturbadas?", "",
              "| Métrica | Media originales | Media perturbadas |", "|---|---|---|"]
        for n in nombres:
            orig = [s for i, r in sal.items() if not salidas.get(i, {}).get("perturbacion") for s in _scores(r, n)]
            pert = [s for i, r in sal.items() if salidas.get(i, {}).get("perturbacion") for s in _scores(r, n)]
            L.append(f"| {n} | {_f(_media(orig))} | {_f(_media(pert))} |")
        errores = [(i, k, v["error"]) for i, r in sal.items() for k, v in r.items() if isinstance(v, dict) and "error" in v]
        if errores:
            L += ["", "Métricas con error (se reintentan en la próxima corrida si se borra la entrada o con --rehacer):"]
            L += [f"- {i} · {k}: {e[:160]}" for i, k, e in errores]
    (REPORTS / "deepeval.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# --------------------------------------------------------------------------------------------------- calibrar
def _leer_etiquetas(path):
    from openpyxl import load_workbook
    hoja = load_workbook(path, data_only=True)["Etiquetar"]
    cols = {"fiel": 6, "completa": 7, "sin_consejo": 8, "aceptable": 9}
    out = {}
    for fila in hoja.iter_rows(min_row=2):
        sid = fila[0].value
        if not sid:
            continue
        valores = {}
        for crit, col in cols.items():
            v = (fila[col - 1].value or "").strip().lower()
            valores[crit] = True if v in ("sí", "si") else False if v == "no" else None
        out[sid] = valores
    return out


def _kappa(pares):
    """Kappa de Cohen para pares (a, b) booleanos."""
    n = len(pares)
    if not n:
        return None
    po = sum(a == b for a, b in pares) / n
    pa, pb = sum(a for a, _ in pares) / n, sum(b for _, b in pares) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def calibrar():
    archivos = sorted(CAL.glob("etiquetas_*.xlsx"))
    if not archivos:
        sys.exit(f"No hay planillas completadas en {CAL} (etiquetas_<iniciales>.xlsx)")
    res = _cargar_resultados().get("salidas", {})
    items = json.loads(SALIDAS.read_text(encoding="utf-8"))["salidas"]
    etiquetas = {a.stem.removeprefix("etiquetas_"): _leer_etiquetas(a) for a in archivos}
    personas = list(etiquetas)

    def observaciones(crit, metrica_por_tipo):
        """[(score, humano, item, metrica)] con consenso humano por mayoría (empates excluidos)."""
        out = []
        for it in items:
            votos = [etiquetas[p].get(it["id_planilla"], {}).get(crit) for p in personas]
            votos = [v for v in votos if v is not None]
            if not votos or votos.count(True) == votos.count(False):
                continue
            metrica = metrica_por_tipo[it["tipo"]]
            xs = _scores(res.get(it["id_interno"], {}), metrica)
            if xs:
                out.append((_media(xs), votos.count(True) > votos.count(False), it, metrica))
        return out

    def matriz(obs, umbral_de):
        pares = [(score >= umbral_de(m), humano) for score, humano, _, m in obs]
        cm = {"VP": 0, "FP": 0, "VN": 0, "FN": 0}
        for juez, humano in pares:
            cm[("V" if juez == humano else "F") + ("P" if juez else "N")] += 1
        acuerdo = sum(a == b for a, b in pares) / len(pares) if pares else None
        return acuerdo, _kappa(pares), cm

    L = ["# Calibración del juez contra etiquetas humanas", "",
         f"Juez: `{_cargar_resultados().get('juez')}` · etiquetadores: {', '.join(personas)} · salidas: {len(items)}.",
         "Juez aprueba = score de la métrica ≥ umbral. Consenso humano = mayoría (empates excluidos). "
         "FP = el juez aprueba una salida que las personas rechazan (el error más grave en este dominio).", ""]
    detalle, barrido = [], []
    for version, criterios in VERSIONES.items():
        filas = []
        for crit, metrica_por_tipo in criterios.items():
            obs = observaciones(crit, metrica_por_tipo)
            if not obs:
                continue
            acuerdo, kappa, cm = matriz(obs, lambda m: UMBRALES[m])
            metricas = " / ".join(f"{m} ({UMBRALES[m]})" for m in sorted(set(metrica_por_tipo.values())))
            filas.append(f"| {TITULOS[crit]} | {metricas} | {len(obs)} | {_f(acuerdo)} | {_f(kappa)} | {cm['VP']} | "
                         f"{cm['FP']} | {cm['VN']} | {cm['FN']} |")
            for score, humano, it, metrica in obs:
                if (score >= UMBRALES[metrica]) != humano:
                    detalle.append(f"- {version} · {it['id_planilla']} ({it['id_interno']}) · {TITULOS[crit]}: humano "
                                   f"{'Sí' if humano else 'No'}, juez {metrica} = {score:.2f}")
            # Barrido de umbrales por métrica: ¿existe un umbral que separe lo que las personas aprueban?
            for metrica in sorted(set(metrica_por_tipo.values())):
                sub = [o for o in obs if o[3] == metrica]
                if not sub:
                    continue
                candidatos = sorted({round(o[0], 4) for o in sub} | {1.01})
                mejor = max(candidatos, key=lambda t: (matriz(sub, lambda m: t)[0], -matriz(sub, lambda m: t)[2]["FP"], t))
                a, k, cm = matriz(sub, lambda m: mejor)
                barrido.append(f"| {version} | {TITULOS[crit]} | {metrica} | {len(sub)} | {UMBRALES[metrica]} → "
                               f"{'>1 (rechaza todo)' if mejor > 1 else mejor} | {_f(a)} | {cm['FP']} | {cm['FN']} |")
        if filas:
            L += [f"## Juez {version}", "",
                  "| Criterio humano | Métrica del juez | n | Acuerdo | Kappa | VP | FP | VN | FN |",
                  "|---|---|---|---|---|---|---|---|---|"] + filas + [""]
    if barrido:
        L += ["## Barrido de umbrales", "",
              "Umbral que maximiza el acuerdo con las personas (desempate: menos FP). Con 15 salidas es orientativo: "
              "elegir el umbral con los mismos datos con que se mide lo sobreajusta.", "",
              "| Versión | Criterio | Métrica | n | Umbral actual → mejor | Acuerdo | FP | FN |",
              "|---|---|---|---|---|---|---|---|"] + barrido + [""]
    if len(personas) > 1:
        L += ["", "## Acuerdo entre personas", "", "| Criterio | Pares | Kappa |", "|---|---|---|"]
        for crit, (titulo, _) in CRITERIOS.items():
            for i, a in enumerate(personas):
                for b in personas[i + 1:]:
                    pares = [(etiquetas[a][s][crit], etiquetas[b][s][crit]) for s in etiquetas[a]
                             if s in etiquetas[b] and etiquetas[a][s][crit] is not None and etiquetas[b][s][crit] is not None]
                    L.append(f"| {titulo} | {a}–{b} ({len(pares)}) | {_f(_kappa(pares))} |")
    L += ["", "## Desacuerdos juez vs humanos", ""] + (detalle or ["Ninguno."])
    (REPORTS / "calibracion_juez.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("comando", choices=["generar", "rearmar", "juzgar", "reporte", "calibrar"])
    ap.add_argument("--solo", choices=["retrieval", "salidas"])
    ap.add_argument("--repeticiones", type=int, default=1)
    ap.add_argument("--rehacer", action="store_true")
    a = ap.parse_args()
    {"generar": generar, "rearmar": rearmar, "reporte": reporte, "calibrar": calibrar,
     "juzgar": lambda: juzgar(a.solo, a.repeticiones, a.rehacer)}[a.comando]()
