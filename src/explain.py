"""Explicación de una predicción individual: SHAP (TreeSHAP) con respaldo de Shapley exacto si shap no está instalado.

Todo se expresa en ESCALA DE PROBABILIDAD: base (probabilidad promedio del modelo sobre la referencia) + suma de
aportes = probabilidad de este paciente. La propiedad aditiva se verifica y se informa (`suma_ok`)."""
import numpy as np, pandas as pd
from src.config import FEATURES, LABELS
from src.ml import datos_a_frame

NOMBRES = {**LABELS, "sexo_M": "sexo"}
BOOL = ("tos_productiva", "disnea", "dolor_pleuritico", "epoc")

def _shap_values(bundle, X_imp):
    import shap
    pipe = bundle["pipeline"]; rf = pipe.named_steps["rf"]
    # Interventional con referencia = muestra de entrenamiento: la base es la probabilidad promedio real del modelo
    # sobre esa muestra (con la base por defecto saldría 0,50 por los pesos balanceados del entrenamiento).
    ref = pd.DataFrame(pipe.named_steps["imp"].transform(bundle["background"]), columns=FEATURES)
    ex = shap.TreeExplainer(rf, data=ref, feature_perturbation="interventional", model_output="probability")
    sv = ex.shap_values(X_imp, check_additivity=False)   # la aditividad se verifica y se informa en explicar()
    sv = np.asarray(sv[1]) if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 3:        # (n, features, clases)
        sv = sv[:, :, 1]
    base = np.atleast_1d(ex.expected_value)
    return sv[0], float(base[1] if len(base) > 1 else base[0])

def _shapley_exacto(bundle, X, n_bg=30):
    """Respaldo sin dependencias: valores de Shapley EXACTOS (2^10 coaliciones) sobre la probabilidad, con
    distribución de referencia = muestra de entrenamiento. Mismo concepto que SHAP: suman p(x) - E[p(referencia)]."""
    from itertools import product
    from math import factorial
    pipe, bg = bundle["pipeline"], bundle["background"].iloc[:n_bg]
    n = len(FEATURES); x = X.iloc[0]
    masks = np.array(list(product([0, 1], repeat=n)), dtype=bool)               # (1024, 10)
    filas = np.where(masks[:, None, :], x.values[None, None, :], bg.values[None, :, :])   # (1024, n_bg, 10)
    v = pipe.predict_proba(pd.DataFrame(filas.reshape(-1, n), columns=FEATURES))[:, 1].reshape(len(masks), -1).mean(1)
    clave = {tuple(m): v[i] for i, m in enumerate(masks)}
    phi = np.zeros(n)
    for i in range(n):
        for m in masks:
            if m[i]: continue
            k = m.sum(); w = factorial(k) * factorial(n - k - 1) / factorial(n)
            con = m.copy(); con[i] = True
            phi[i] += w * (clave[tuple(con)] - clave[tuple(m)])
    return phi, float(clave[tuple([False] * n)])

def fmt_valor(f, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "No sé (imputado)"
    if f == "sexo_M":
        return "M" if v == 1 else "F"
    if f in BOOL:
        return "sí" if v == 1 else "no"
    return f"{v:g}"

def explicar(bundle, datos, top=4):
    X = datos_a_frame(datos)
    imp = bundle["pipeline"].named_steps["imp"].transform(X)
    X_imp = pd.DataFrame(imp, columns=FEATURES)
    p = float(bundle["pipeline"].predict_proba(X)[0, 1])
    try:
        (contrib, base), metodo = _shap_values(bundle, X_imp), "SHAP (TreeSHAP)"
    except Exception:
        (contrib, base), metodo = _shapley_exacto(bundle, X), "Shapley exacto (respaldo, shap no instalado)"
    items = []
    for f, c, v, vi in zip(FEATURES, contrib, X.iloc[0].values, X_imp.iloc[0].values):
        faltante = bool(np.isnan(v))
        items.append({"clave": f, "variable": NOMBRES[f], "valor": fmt_valor(f, v), "contribucion": float(c),
                      "efecto": "sube" if c > 0 else "baja", "faltante": faltante, "valor_usado": float(vi)})
    items.sort(key=lambda d: -abs(d["contribucion"]))
    suma = float(base + sum(d["contribucion"] for d in items))
    return {"metodo": metodo, "base": base, "probabilidad": p, "suma": suma, "suma_ok": abs(suma - p) <= 0.02,   # TreeSHAP puede diferir ~0,01 por precisión numérica
            "factores": items[:top], "todas": items}
