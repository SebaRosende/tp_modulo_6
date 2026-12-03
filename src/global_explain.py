"""Explicaciones globales y errores por subgrupo (pantalla Explicabilidad B y D).

- Árbol sustituto: un DecisionTree chico entrenado para IMITAR las predicciones del RandomForest (no la etiqueta real).
  Se informa su fidelidad (coincidencia con el RF en test). Es una aproximación del clasificador, no el clasificador.
- Regla para un paciente: el camino de ese paciente en el árbol sustituto. Precisión = % de pacientes de test que
  cumplen la regla y reciben la MISMA predicción del RF; cobertura = % de pacientes de test que la cumplen.
- Errores por subgrupo: matriz de confusión real del RF sobre test, total y por sexo / franja etaria.
Todo se calcula con el modelo y el split reales."""
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from src import ml
from src.config import FEATURES, LABELS, SEED, THRESHOLD
from src.explain import BOOL

NOMBRE = {**LABELS, "sexo_M": "sexo masculino"}

def franja(e):
    return "18-44" if e < 45 else ("45-64" if e < 65 else "65+")

class Global:
    def __init__(self, bundle, max_depth=3):
        _, _, (Xtr, Xte, ytr, yte, dtr, dte) = ml.split()
        pipe, imp = bundle["pipeline"], bundle["pipeline"].named_steps["imp"]
        self.Xtr_imp = pd.DataFrame(imp.transform(Xtr), columns=FEATURES)
        self.Xte_imp = pd.DataFrame(imp.transform(Xte), columns=FEATURES)
        self.rf_tr = (pipe.predict_proba(Xtr)[:, 1] >= THRESHOLD).astype(int)
        self.p_te = pipe.predict_proba(Xte)[:, 1]
        self.rf_te = (self.p_te >= THRESHOLD).astype(int)
        self.tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=40, random_state=SEED)
        self.tree.fit(self.Xtr_imp, self.rf_tr)
        self.fidelidad = float((self.tree.predict(self.Xte_imp) == self.rf_te).mean())
        self.test = dte.reset_index(drop=True).assign(y=yte, pred=self.rf_te, p=self.p_te)
        self.test["franja"] = self.test["edad"].apply(franja)

    # ---------- reglas ----------
    @staticmethod
    def _fusionar(conds):
        """Une las condiciones del camino por variable (cota inferior / superior más estricta) y las redacta con
        los valores que puede tomar la variable (enteros para edad, SpO₂, FR, FC; un decimal para temperatura)."""
        cotas = {}
        for f, op, thr in conds:
            lo, hi = cotas.get(f, (None, None))
            if op == "≤": hi = thr if hi is None else min(hi, thr)
            else: lo = thr if lo is None else max(lo, thr)
            cotas[f] = (lo, hi)
        out = []
        for f, (lo, hi) in cotas.items():
            if f in BOOL:
                out.append((f, NOMBRE[f] if lo is not None else f"sin {NOMBRE[f]}")); continue
            if f == "sexo_M":
                out.append((f, "sexo M" if lo is not None else "sexo F")); continue
            paso = 0.1 if f == "temperatura" else 1
            r = lambda v: f"{v:.1f}" if paso == 0.1 else f"{v:.0f}"
            a = None if lo is None else np.floor(lo / paso + 1e-9) * paso + paso   # primer valor posible > lo
            b = None if hi is None else np.floor(hi / paso + 1e-9) * paso          # último valor posible <= hi
            n = NOMBRE[f]
            if a is not None and b is not None:
                out.append((f, f"{n} = {r(a)}" if abs(a - b) < 1e-9 else f"{n} entre {r(a)} y {r(b)}"))
            elif a is not None: out.append((f, f"{n} ≥ {r(a)}"))
            else: out.append((f, f"{n} ≤ {r(b)}"))
        return out

    def _camino(self, x_imp):
        t = self.tree.tree_; nodo, conds = 0, []
        while t.children_left[nodo] != -1:
            f, thr = FEATURES[t.feature[nodo]], float(t.threshold[nodo])
            izq = x_imp[f] <= thr
            conds.append((f, "≤" if izq else ">", thr))
            nodo = t.children_left[nodo] if izq else t.children_right[nodo]
        return conds, nodo

    def _cumple(self, X, conds):
        m = np.ones(len(X), dtype=bool)
        for f, op, thr in conds:
            m &= (X[f] <= thr).values if op == "≤" else (X[f] > thr).values
        return m

    def regla_paciente(self, bundle, datos):
        x_imp = pd.DataFrame(bundle["pipeline"].named_steps["imp"].transform(ml.datos_a_frame(datos)), columns=FEATURES).iloc[0]
        conds, hoja = self._camino(x_imp)
        salida = int(np.argmax(self.tree.tree_.value[hoja][0]))
        m = self._cumple(self.Xte_imp, conds)
        prec = float((self.rf_te[m] == salida).mean()) if m.any() else None
        falt = ml.datos_a_frame(datos).iloc[0].isna()
        return {"condiciones": [{"texto": txt, "variable": NOMBRE[f], "clave": f, "valor": float(x_imp[f]),
                                 "imputado": bool(falt[f])} for f, txt in self._fusionar(conds)],
                "salida": "neumonía" if salida else "no neumonía", "precision": prec, "cobertura": float(m.mean()),
                "hoja": int(hoja)}

    def reglas(self):
        """Todas las hojas del árbol sustituto como reglas SI ... ENTONCES, con n en test."""
        t, out = self.tree.tree_, []
        def rec(nodo, conds):
            if t.children_left[nodo] == -1:
                m = self._cumple(self.Xte_imp, conds)
                val = t.value[nodo][0]; salida = int(np.argmax(val))
                out.append({"hoja": int(nodo), "condiciones": [txt for _, txt in self._fusionar(conds)],
                            "salida": "neumonía" if salida else "no neumonía", "n_test": int(m.sum()),
                            "p_media_rf": float(self.p_te[m].mean()) if m.any() else None})
                return
            f, thr = FEATURES[t.feature[nodo]], float(t.threshold[nodo])
            rec(t.children_left[nodo], conds + [(f, "≤", thr)]); rec(t.children_right[nodo], conds + [(f, ">", thr)])
        rec(0, [])
        return out

    # ---------- errores por subgrupo ----------
    def grupos(self):
        return ["Todos", "sexo=F", "sexo=M", "franja=18-44", "franja=45-64", "franja=65+"]

    def confusion(self, grupo="Todos"):
        d = self.test
        if grupo != "Todos":
            col, val = grupo.split("="); d = d[d[col] == val]
        y, p = d["y"].values, d["pred"].values
        tp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 1)).sum())
        fp, tn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 0)).sum())
        div = lambda a, b: a / b if b else None
        return {"grupo": grupo, "n": len(d), "tp": tp, "fn": fn, "fp": fp, "tn": tn, "prevalencia": float(y.mean()) if len(d) else None,
                "sensibilidad": div(tp, tp + fn), "especificidad": div(tn, tn + fp), "vpp": div(tp, tp + fp),
                "tasa_fn": div(fn, tp + fn), "fpr": div(fp, fp + tn)}

    def tabla_subgrupos(self):
        return [self.confusion(g) for g in self.grupos()[1:]]

    def hallazgos(self):
        """Frases generadas a partir de los números (no escritas a mano)."""
        tab = {r["grupo"]: r for r in self.tabla_subgrupos()}
        fr = [tab[g] for g in ("franja=18-44", "franja=45-64", "franja=65+")]
        peor_fn = max(fr, key=lambda r: r["tasa_fn"] or 0); mejor_fn = min(fr, key=lambda r: r["tasa_fn"] or 1)
        peor_fp = max(fr, key=lambda r: r["fpr"] or 0)
        sx = abs((tab["sexo=F"]["tasa_fn"] or 0) - (tab["sexo=M"]["tasa_fn"] or 0))
        return [f"Falsos negativos por franja: el más alto es {peor_fn['grupo'].split('=')[1]} "
                f"({peor_fn['tasa_fn']:.0%}) y el más bajo {mejor_fn['grupo'].split('=')[1]} ({mejor_fn['tasa_fn']:.0%}).",
                f"Falsos positivos: el más alto es {peor_fp['grupo'].split('=')[1]} ({peor_fp['fpr']:.0%}); "
                f"ese grupo tiene prevalencia {peor_fp['prevalencia']:.2f}, que explica parte de la diferencia.",
                f"Por sexo la diferencia en falsos negativos es de {sx:.0%}.",
                "El dataset no tiene etnia ni nivel socioeconómico: no se pueden evaluar. Con datos sintéticos no se "
                "puede concluir sesgo clínico."]
