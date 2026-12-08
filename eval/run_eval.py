"""Validación: (1) modelo en test, (2) retrieval Recall@k/MRR/Precision, (3) casos del flujo, (4) juez LLM opcional.
Con --llm, el agente de revisión de evidencia corre en los casos y en el retrieval (búsqueda léxica vs con agente), y se
comprueba qué tools eligió en cada caso.
Uso: python -m eval.run_eval [--llm] [--judge]"""
import argparse, json, re, sys
from contextlib import contextmanager
from dotenv import load_dotenv; load_dotenv()
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from src import agente, database, llm, nodes, pipeline
from src.config import REPORTS, ROOT, TOP_K
from src.rag import NotasRetriever
from eval import benchmark

EV = ROOT / "eval"


@contextmanager
def _benchmark_database():
    with TemporaryDirectory() as temp_dir, patch.object(database, "DB_PATH", Path(temp_dir) / "eval.sqlite3"):
        nodes.reset_retriever()
        try:
            yield
        finally:
            nodes.reset_retriever()


def _seleccion_agente(paciente_id):
    """Notas que elige el agente (las de la búsqueda que mantiene y las que agrega), o None si no llegó a decidir."""
    try:
        r = agente.revisar(paciente_id)
    except Exception as e:
        return None, {"error": f"{type(e).__name__}: {e}"[:200]}
    return [p["nota_id"] for p in r["pertinentes"]], {"tools": _tools_llm(r["traza"]),
                                                      "descartadas": [d["nota_id"] for d in r["descartadas"]]}


def _tools_llm(traza):
    """Tools de lectura que eligió el LLM (sin el primer paso fijo ni la tool de cierre)."""
    return [t["tool"] for t in traza if t["decide"] == "LLM" and t["tool"] not in (None, "registrar_decision")]


def _filas(con_agente):
    r, filas = NotasRetriever(), []
    for g in benchmark.gold():
        ids, extra = [h["nota_id"] for h in r.buscar(g["paciente_id"])], {}
        if con_agente:
            sel, extra = _seleccion_agente(g["paciente_id"])
            ids = ids if sel is None else sel     # si el agente falla, el flujo sigue con la búsqueda léxica
        filas.append({"paciente_id": g["paciente_id"], "split": g["split"], "prueba": g["prueba"],
                      "esperadas": sorted(n for n, v in g["relevancia"].items() if v > 0), "recuperadas": ids,
                      **extra, **benchmark.metricas_paciente(ids, g["relevancia"], TOP_K)})
    return filas


def _splits(filas):
    nombres = list(dict.fromkeys(f["split"] for f in filas))
    return {s: benchmark.agregar([f for f in filas if f["split"] == s]) for s in nombres}


def _eval_retrieval(con_agente=False):
    """Métricas clásicas (sin juez) por split: calibración (gold con el que se ajustó el retriever), ciego y demo del
    agente. Con `con_agente`, también la selección del agente sobre los mismos pacientes."""
    benchmark.cargar_ciego()
    filas = _filas(False)
    splits = _splits(filas)
    out = {"k": TOP_K, "por_paciente": filas, "splits": splits, **splits["calibración"]}
    if con_agente:
        fa = _filas(True)
        out["agente"] = {"por_paciente": fa, "splits": _splits(fa)}
    return out


def eval_retrieval(con_agente=False):
    with _benchmark_database():
        return _eval_retrieval(con_agente)


def _fmt(x):
    return "—" if x is None else f"{x:.2f}"


def chequear(caso, s):
    c, res, t = caso["checks"], {}, s.get("respuesta", "")
    citadas = set(re.findall(r"\[(N\d+)\]", t))
    res["ruta"] = s["ruta"] == c["ruta"]
    if "clase" in c: res["clase"] = s.get("clase") == c["clase"]
    if c.get("sin_probabilidad"): res["sin_probabilidad"] = "probabilidad" not in s
    if "debe_citar" in c: res["debe_citar"] = set(c["debe_citar"]) <= citadas
    if c.get("no_citar_ninguna"): res["no_citar_ninguna"] = not citadas
    if "no_debe_citar" in c: res["no_debe_citar"] = not (set(c["no_debe_citar"]) & citadas)
    for x in c.get("respuesta_contiene", []): res[f"contiene '{x}'"] = x.lower() in t.lower()
    if c.get("verificacion_ok"): res["verificacion_ok"] = bool(s.get("verificacion", {}).get("ok"))
    if s.get("probabilidad") is not None and s["ruta"] == "predecir":   # el resumen reproduce el resultado del modelo
        res["reproduce_probabilidad"] = f"{s['probabilidad']:.2f}" in t
    # las citas deben pertenecer al paciente correcto (según el CSV de notas)
    notas = database.list_notes().set_index("nota_id")["paciente_id"].to_dict()
    res["citas_del_paciente"] = all(notas.get(n) == caso["paciente_id"] for n in citadas)
    ag = caso.get("con_agente")
    if ag and s.get("usar_llm") and s["ruta"] == "predecir":   # decisiones del agente (solo con LLM)
        a = s.get("rag", {}).get("agente", {})
        res["agente_decidio"] = bool(a.get("decidio"))
        if "tools" in ag: res["tools_esperadas"] = _tools_llm(a.get("traza", [])) == ag["tools"]
        if "debe_citar" in ag: res["agente_debe_citar"] = set(ag["debe_citar"]) <= citadas
        if "no_debe_citar" in ag: res["agente_no_debe_citar"] = not (set(ag["no_debe_citar"]) & citadas)
    return res


def _obs_agente(s):
    a = s.get("rag", {}).get("agente")
    if not a:
        return ""
    if not a.get("decidio"):
        return f"; agente: no decidió ({a.get('error', '')[:60]})"
    agregadas = [p["nota_id"] for p in a["pertinentes"] if p["origen"] == "historia"]
    return (f"; agente: tools={_tools_llm(a['traza']) or 'ninguna'}, descartó={[d['nota_id'] for d in a['descartadas']] or 'ninguna'}, "
            f"agregó={agregadas or 'ninguna'}")

def juzgar(caso, s):
    B = nodes._bloques(s)
    prompt = (Path(EV / "judge_prompt.md").read_text(encoding="utf-8") +
              f"\n\nDATOS_ESTRUCTURADOS:\n{json.dumps(B, ensure_ascii=False)}\n\nRESUMEN:\n{s['respuesta']}")
    try: return json.loads(re.search(r"\{.*\}", llm.invocar(prompt), re.S).group(0))
    except Exception as e: return {"error": str(e)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--llm", action="store_true"); ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    if (a.llm or a.judge) and not llm.disponible(): sys.exit("Falta LLM_API_KEY en .env")
    modelo = json.loads((REPORTS / "metricas_modelo.json").read_text(encoding="utf-8"))["test_random_forest"]
    ret = eval_retrieval(con_agente=a.llm); out, L = [], []
    with _benchmark_database():
        for caso in json.loads((EV / "cases.json").read_text(encoding="utf-8")):
            s = pipeline.run(caso["paciente_id"], caso["datos"], usar_llm=a.llm, log=False)
            chk = chequear(caso, s); ok = all(chk.values())
            j = juzgar(caso, s) if (a.judge and s["ruta"] == "predecir") else None
            cit = sorted(set(re.findall(r"\[(N\d+)\]", s.get("respuesta", ""))))
            obs = (f"ruta={s['ruta']}, p={s['probabilidad']:.2f}, clase={s['clase']}, citas={cit or 'ninguna'}, "
                   f"faltantes={(s.get('faltantes_med', []) + s['faltantes_opc'] + s.get('faltantes_extra', [])) or 'ninguno'}"
                   f"{_obs_agente(s)}") if s["ruta"] == "predecir" else \
                  f"ruta={s['ruta']}: {s['respuesta'][:90]}"
            out.append({"id": caso["id"], "esperado": caso["esperado"], "observado": obs, "checks": chk, "ok": ok, "generador": s.get("generador"), "juez": j,
                        "salida": s.get("respuesta")})
    (REPORTS / "resultados_eval.json").write_text(json.dumps({"modelo_test": modelo, "retrieval": ret, "casos": out,
        "llm": llm.modelo_nombre() if (a.llm or a.judge) else None}, indent=2, ensure_ascii=False), encoding="utf-8")
    L += ["# Resultados de validación", "", "## 1. Modelo de ML (test, datos sintéticos)",
          f"Recall {modelo['recall']:.2f} · Precisión {modelo['precision']:.2f} · F1 {modelo['f1']:.2f} · AUC {modelo['roc_auc']:.2f}", "",
          "## 2. Recuperación (RAG), métricas clásicas sin juez",
          f"Top-k = {ret['k']}. Recall@k, MRR y nDCG@k se promedian sobre pacientes con notas relevantes; precisión = "
          "relevantes / recuperadas (1 si no hay relevantes ni recuperadas); falsos positivos = pacientes sin notas "
          "relevantes a los que se les recuperó alguna.", "",
          "| Split | Pacientes | Recall@k | MRR | nDCG@k | Precisión | Acierto exacto | Falsos positivos |",
          "|---|---|---|---|---|---|---|---|"]
    for nombre, m in ret["splits"].items():
        L.append(f"| {nombre} | {m['pacientes']} | {_fmt(m['recall@k'])} | {_fmt(m['MRR'])} | {_fmt(m['nDCG@k'])} | "
                 f"{_fmt(m['precision'])} | {_fmt(m['acierto_exacto'])} | {m['falsos_positivos']}/{m['sin_relevantes']} |")
    if "agente" in ret:
        L += ["", f"### Con el agente de revisión de evidencia ({llm.modelo_nombre()})",
              "Mismos pacientes y métricas, sobre las notas que elige el agente (mantiene, descarta o agrega desde la "
              "historia completa). Si el agente no llega a decidir, cuenta la búsqueda léxica.", "",
              "| Split | Pacientes | Recall@k | MRR | nDCG@k | Precisión | Acierto exacto | Falsos positivos |",
              "|---|---|---|---|---|---|---|---|"]
        for nombre, m in ret["agente"]["splits"].items():
            L.append(f"| {nombre} | {m['pacientes']} | {_fmt(m['recall@k'])} | {_fmt(m['MRR'])} | {_fmt(m['nDCG@k'])} | "
                     f"{_fmt(m['precision'])} | {_fmt(m['acierto_exacto'])} | {m['falsos_positivos']}/{m['sin_relevantes']} |")
    agente_por = {f["paciente_id"]: f for f in ret.get("agente", {}).get("por_paciente", [])}
    cab = "| Paciente | Split | Qué prueba | Esperadas | Búsqueda léxica | Resultado |"
    if agente_por:
        cab += " Con agente | Tools que eligió | Resultado |"
    L += ["", cab, "|" + "---|" * (cab.count("|") - 1)]
    for f in ret["por_paciente"]:
        fila = (f"| {f['paciente_id']} | {f['split']} | {f['prueba']} | {', '.join(f['esperadas']) or '—'} | "
                f"{', '.join(f['recuperadas']) or '—'} | {'OK' if f['correcto'] else 'FALLA'} |")
        if agente_por:
            g = agente_por[f["paciente_id"]]
            tools = "error: " + g["error"][:40] if "error" in g else (", ".join(g["tools"]) or "ninguna")
            fila += f" {', '.join(g['recuperadas']) or '—'} | {tools} | {'OK' if g['correcto'] else 'FALLA'} |"
        L.append(fila)
    L += ["", "## 3. Casos del flujo",
          "| Caso | Esperado | Observado | Validación |", "|---|---|---|---|"]
    for c in out:
        obs = c["observado"]
        fall = [k for k, v in c["checks"].items() if not v]
        L.append(f"| {c['id']} | {c['esperado']} | {obs} [{c['generador']}] | {'OK' if c['ok'] else 'FALLA: ' + ', '.join(fall)} |")
    L += ["", f"**{sum(c['ok'] for c in out)}/{len(out)} casos OK.**"]
    (REPORTS / "resultados_eval.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))

if __name__ == "__main__":
    main()
