"""Validación: (1) modelo en test, (2) retrieval Recall@k/MRR/Precision, (3) casos del agente, (4) juez LLM opcional.
Uso: python -m eval.run_eval [--llm] [--judge]"""
import argparse, json, re, sys
from contextlib import contextmanager
from dotenv import load_dotenv; load_dotenv()
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from src import database, llm, nodes, pipeline
from src.config import REPORTS, ROOT
from src.rag import NotasRetriever

EV = ROOT / "eval"


@contextmanager
def _benchmark_database():
    with TemporaryDirectory() as temp_dir, patch.object(database, "DB_PATH", Path(temp_dir) / "eval.sqlite3"):
        nodes.reset_retriever()
        try:
            yield
        finally:
            nodes.reset_retriever()


def _eval_retrieval():
    r, gold, filas = NotasRetriever(), json.loads((EV / "retrieval_gold.json").read_text(encoding="utf-8")), []
    for g in gold:
        ids = [h["nota_id"] for h in r.buscar(g["paciente_id"])]
        rel = set(g["relevantes"]); hit = [i for i in ids if i in rel]
        filas.append({"paciente_id": g["paciente_id"], "esperadas": sorted(rel), "recuperadas": ids,
                      "recall": (len(hit) / len(rel)) if rel else None,
                      "precision": (len(hit) / len(ids)) if ids else (1.0 if not rel else 0.0),
                      "rr": next((1 / (i + 1) for i, x in enumerate(ids) if x in rel), 0.0) if rel else None,
                      "correcto": set(ids) == rel})
    con = [f for f in filas if f["recall"] is not None]
    return {"por_paciente": filas, "recall@3": sum(f["recall"] for f in con) / len(con), "MRR": sum(f["rr"] for f in con) / len(con),
            "precision": sum(f["precision"] for f in filas) / len(filas), "acierto_exacto": sum(f["correcto"] for f in filas) / len(filas)}


def eval_retrieval():
    with _benchmark_database():
        return _eval_retrieval()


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
    return res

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
    ret = eval_retrieval(); out, L = [], []
    with _benchmark_database():
        for caso in json.loads((EV / "cases.json").read_text(encoding="utf-8")):
            s = pipeline.run(caso["paciente_id"], caso["datos"], usar_llm=a.llm, log=False)
            chk = chequear(caso, s); ok = all(chk.values())
            j = juzgar(caso, s) if (a.judge and s["ruta"] == "predecir") else None
            cit = sorted(set(re.findall(r"\[(N\d+)\]", s.get("respuesta", ""))))
            obs = (f"ruta={s['ruta']}, p={s['probabilidad']:.2f}, clase={s['clase']}, citas={cit or 'ninguna'}, "
                   f"faltantes={(s.get('faltantes_med', []) + s['faltantes_opc'] + s.get('faltantes_extra', [])) or 'ninguno'}") if s["ruta"] == "predecir" else \
                  f"ruta={s['ruta']}: {s['respuesta'][:90]}"
            out.append({"id": caso["id"], "esperado": caso["esperado"], "observado": obs, "checks": chk, "ok": ok, "generador": s.get("generador"), "juez": j,
                        "salida": s.get("respuesta")})
    (REPORTS / "resultados_eval.json").write_text(json.dumps({"modelo_test": modelo, "retrieval": ret, "casos": out,
        "llm": llm.modelo_nombre() if (a.llm or a.judge) else None}, indent=2, ensure_ascii=False), encoding="utf-8")
    L += ["# Resultados de validación", "", "## 1. Modelo de ML (test, datos sintéticos)",
          f"Recall {modelo['recall']:.2f} · Precisión {modelo['precision']:.2f} · F1 {modelo['f1']:.2f} · AUC {modelo['roc_auc']:.2f}", "",
          "## 2. Recuperación (RAG)", f"Recall@3 {ret['recall@3']:.2f} · MRR {ret['MRR']:.2f} · Precisión {ret['precision']:.2f} · "
          f"Acierto exacto por paciente {ret['acierto_exacto']:.2f}", "", "## 3. Casos del agente",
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
