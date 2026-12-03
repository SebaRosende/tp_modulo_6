"""Fairness: errores del modelo por subgrupo (sexo y franja etaria) sobre el conjunto de test."""
import json, numpy as np, pandas as pd
from src import ml
from src.config import REPORTS, THRESHOLD, DATA

def _franja(e):
    return "18-44" if e < 45 else ("45-64" if e < 65 else "65+")

def _fila(g):
    y, p = g["y"].values, g["pred"].values
    tp, fn = ((p == 1) & (y == 1)).sum(), ((p == 0) & (y == 1)).sum()
    fp, tn = ((p == 1) & (y == 0)).sum(), ((p == 0) & (y == 0)).sum()
    return {"n": int(len(g)), "prevalencia": float(y.mean()), "tasa_seleccion": float(p.mean()),
            "recall_TPR": float(tp / (tp + fn)) if tp + fn else None, "FPR": float(fp / (fp + tn)) if fp + tn else None,
            "precision": float(tp / (tp + fp)) if tp + fp else None, "positivos_reales": int(tp + fn)}

def analizar():
    bundle = ml.load()
    te = pd.read_csv(DATA / "test_split.csv")
    te["pred"] = (bundle["pipeline"].predict_proba(ml.to_frame(te))[:, 1] >= THRESHOLD).astype(int)
    te["y"] = te["neumonia"]; te["franja"] = te["edad"].apply(_franja)
    res = {"umbral": THRESHOLD, "n_test": len(te)}
    for col in ["sexo", "franja"]:
        res[col] = {str(k): _fila(g) for k, g in te.groupby(col)}
    brechas = {}
    for col in ["sexo", "franja"]:
        tpr = [v["recall_TPR"] for v in res[col].values() if v["recall_TPR"] is not None]
        fpr = [v["FPR"] for v in res[col].values() if v["FPR"] is not None]
        brechas[col] = {"max_diff_recall": max(tpr) - min(tpr), "max_diff_FPR": max(fpr) - min(fpr)}
    res["brechas"] = brechas
    try:   # verificación cruzada con fairlearn si está instalado
        from fairlearn.metrics import equalized_odds_difference
        res["fairlearn"] = {c: float(equalized_odds_difference(te["y"], te["pred"], sensitive_features=te[c]))
                            for c in ["sexo", "franja"]}
    except Exception:
        res["fairlearn"] = "no instalado (las tablas se calcularon con pandas)"
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "fairness.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    L = ["# Fairness por subgrupo (conjunto de test, datos sintéticos)", "",
         "| Grupo | n | Prevalencia | Recall (TPR) | FPR | Precisión |", "|---|---|---|---|---|---|"]
    f = lambda v: "–" if v is None else f"{v:.2f}"
    for col in ["sexo", "franja"]:
        for k, v in res[col].items():
            L.append(f"| {col}={k} | {v['n']} | {v['prevalencia']:.2f} | {f(v['recall_TPR'])} | {f(v['FPR'])} | {f(v['precision'])} |")
    L += ["", f"Brecha máxima de recall: sexo {brechas['sexo']['max_diff_recall']:.2f}, franja etaria {brechas['franja']['max_diff_recall']:.2f}.",
          f"fairlearn equalized_odds_difference: {res['fairlearn']}"]
    (REPORTS / "fairness.md").write_text("\n".join(L), encoding="utf-8")
    return res

if __name__ == "__main__":
    print((REPORTS / "fairness.md").read_text(encoding="utf-8") if analizar() else "")
