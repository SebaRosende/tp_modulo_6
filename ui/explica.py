"""Pantalla Explicabilidad (extensión del enunciado): A · Por variable (SHAP), B · Reglas (árbol sustituto),
C · ¿Qué cambiaría? (el modelo real ante otros valores), D · Errores y fairness (matriz de confusión por subgrupo).
Todo se calcula con el modelo, el split de test y la explicación reales."""
import pandas as pd
import streamlit as st
from src import ml
from src.config import LABELS, THRESHOLD
from src.global_explain import franja
from ui import estado
from ui.comun import cap, bundle, confusion_html, fmt, gauge, global_expl, h, html_block
from ui.paciente import TRI, TRI_INV

def vista_a(pid, s):
    ex, p = s["explicacion"], s["probabilidad"]
    st.subheader(f"Por qué el clasificador dio {fmt(p)}")
    st.caption(f"Aporte de cada variable ({ex['metodo']}) desde la probabilidad promedio del modelo ({fmt(ex['base'])}), "
               "en escala de probabilidad. La base más los aportes da la predicción.")
    rows = ex["todas"]; mx = max(0.05, *(abs(t["contribucion"]) for t in rows))
    html_block('<p class="note"><span style="color:var(--up)">■</span> sube la probabilidad &nbsp; '
               '<span style="color:var(--down)">■</span> la baja</p>')
    out = []
    for t in rows:
        c = t["contribucion"]; lado = "left" if c >= 0 else "right"; col = "--up" if c >= 0 else "--down"
        out.append(f'<div class="wfrow"><span>{cap(h(t["variable"]))}<small>{h(t["valor"])}</small></span>'
                   f'<span class="track"><i style="{lado}:50%;width:{abs(c) / mx * 48:.1f}%;background:var({col})"></i></span>'
                   f'<span style="color:var({col});font-family:monospace;text-align:right">{"+" if c >= 0 else "−"}{fmt(abs(c))}</span></div>')
    html_block("".join(out))
    dif = ex["suma"] - p
    (st.success if ex["suma_ok"] else st.warning)(
        f"Comprobación: base {fmt(ex['base'])} + aportes {fmt(ex['suma'] - ex['base'])} = {fmt(ex['suma'], 3)} · "
        f"predicción del modelo {fmt(p, 3)} (diferencia {fmt(dif, 3)}; TreeSHAP puede diferir ~0,01 por precisión numérica).")
    if any(t["faltante"] for t in rows):
        falt = ", ".join(t["variable"] for t in rows if t["faltante"])
        st.caption(f"Faltan: {falt}. El modelo usó la mediana de entrenamiento; ese aporte no equivale a una medición real.")

def vista_b(pid, s):
    g = global_expl(); r = g.regla_paciente(bundle(), s["datos"])
    st.subheader("La predicción en forma de reglas")
    st.caption("Una regla que alcanza para explicar a este paciente y un árbol chico que imita al clasificador para todos.")
    c = st.columns([1, 1.1])
    with c[0]:
        with st.container(border=True):
            st.markdown("**Regla para este paciente**")
            filas = "".join(f'<div class="rc"><span class="kw">{"Y" if i else "SI"}</span><span><b>{h(x["texto"])}</b> '
                            f'<span class="note">· tiene {fmt(x["valor"], 1 if x["clave"] == "temperatura" else 0)}'
                            f'{" (imputado)" if x["imputado"] else ""}</span></span><span class="pill ok">cumple</span></div>'
                            for i, x in enumerate(r["condiciones"]))
            html_block(filas + f'<div class="rc"><span class="kw">ENTONCES</span><b>{h(r["salida"])}</b><span></span></div>')
            prec = "–" if r["precision"] is None else f"{r['precision']:.0%}"
            st.caption(f"En el test, el {prec} de quienes cumplen esta regla reciben la misma predicción del clasificador. "
                       f"La regla aplica al {r['cobertura']:.1%} de los pacientes.")
            pred = "neumonía" if s["probabilidad"] >= THRESHOLD else "no neumonía"
            if pred != r["salida"]:
                st.warning(f"El árbol sustituto dice «{r['salida']}» pero el clasificador dice «{pred}»: "
                           "este paciente cae en la zona donde la aproximación falla.")
    with c[1]:
        with st.container(border=True):
            st.markdown(f"**Árbol que imita al clasificador · coincide en el {g.fidelidad:.0%} del test**")
            li = []
            for x in g.reglas():
                hit = x["hoja"] == r["hoja"]
                li.append(f'<li class="{"hit" if hit else ""}" style="margin:4px 0">SI {" Y ".join(f"<b>{h(c)}</b>" for c in x["condiciones"])} '
                          f'→ {h(x["salida"])} <span class="note">· {"este paciente" if hit else "n " + str(x["n_test"])}</span></li>')
            html_block(f'<ul class="surr" style="list-style:none;padding-left:0">{"".join(li)}</ul>')
            st.caption("Es una aproximación del clasificador, no el clasificador (DecisionTree de profundidad 3 entrenado "
                       "sobre las predicciones del RandomForest).")

SLIDERS = [("temperatura", 35.0, 41.0, 0.1), ("spo2", 80, 100, 1), ("fr", 10, 40, 1), ("fc", 50, 140, 1), ("edad", 18, 95, 1)]
BOOLS = ["tos_productiva", "disnea", "dolor_pleuritico", "epoc"]

def _reset_sim(prefijo):
    for k in [k for k in st.session_state if k.startswith(prefijo)]:
        del st.session_state[k]

def vista_c(pid, s):
    st.subheader("¿Qué cambiaría la predicción?")
    st.caption("Mové los valores y mirá cómo responde el clasificador real. Sirve para ver cuánto depende de una medición casera.")
    d0 = s["datos"]; pref = f"sim_{pid}_{estado.ficha(pid)['version']}_"
    izq, der = st.columns([1.4, 1])
    sim = {"sexo": d0["sexo"]}
    with izq:
        with st.container(border=True):
            for campo, lo, hi, paso in SLIDERS:
                v0 = d0.get(campo)
                c = st.columns([3, 1])
                sin = c[1].checkbox("sin dato", value=v0 is None, key=pref + campo + "_nd",
                                    help="Como el paciente: el modelo imputa la mediana.") if v0 is None else False
                ini = min(max(v0 if v0 is not None else (lo + hi) / 2, lo), hi)
                val = c[0].slider(cap(LABELS[campo]), min_value=lo, max_value=hi, value=type(lo)(ini), step=paso,
                                  key=pref + campo, disabled=bool(sin))
                sim[campo] = None if sin else float(val)
            c = st.columns(2)
            for i, campo in enumerate(BOOLS):
                with c[i % 2]:
                    sim[campo] = TRI[st.radio(cap(LABELS[campo]), list(TRI), index=list(TRI).index(TRI_INV[d0.get(campo)]),
                                              key=pref + campo, horizontal=True)]
            st.button("Volver a los valores del paciente", on_click=_reset_sim, args=(pref,))
    n = ml.predict_proba(bundle(), sim); o = s["probabilidad"]; dlt = n - o
    with der:
        with st.container(border=True):
            st.markdown("**Probabilidad de neumonía**")
            html_block(f'<div class="prob"><b>{fmt(n)}</b></div>{gauge(n)}')
            st.caption("igual que el paciente" if abs(dlt) < 0.005 else f"{'+' if dlt > 0 else '−'}{fmt(abs(dlt))} respecto del paciente ({fmt(o)})")
            if (o >= THRESHOLD) != (n >= THRESHOLD):
                st.warning("Con estos valores la predicción cruza el umbral.")
            st.caption("Con árboles la respuesta cambia a saltos, no de forma suave. Probabilidades cercanas a 0 o 1 indican "
                       "que el bosque está muy seguro (no está calibrado: ver limitaciones del informe).")

def vista_d(pid, s):
    g = global_expl()
    st.subheader("Dónde se equivoca el clasificador")
    st.caption(f"Errores en el conjunto de test (n = {len(g.test)}, umbral {fmt(THRESHOLD)}), en total y por subgrupo.")
    grupo_pac = [f"sexo={s['datos']['sexo']}", f"franja={franja(s['datos']['edad'])}"]
    c = st.columns([1, 1.15])
    with c[0]:
        with st.container(border=True):
            st.markdown("**Matriz de confusión**")
            grp = st.radio("Grupo", g.grupos(), horizontal=True, key=f"grp_{pid}", label_visibility="collapsed")
            html_block(confusion_html(g.confusion(grp), s["probabilidad"] >= THRESHOLD))
            st.caption(f"Este paciente pertenece a {' y '.join(grupo_pac)}.")
    with c[1]:
        with st.container(border=True):
            st.markdown("**Errores por subgrupo**")
            tab = pd.DataFrame([{"Subgrupo": r["grupo"] + (" ◀" if r["grupo"] in grupo_pac else ""), "n": r["n"],
                                 "Prevalencia": r["prevalencia"], "Falsos negativos": r["tasa_fn"], "Falsos positivos": r["fpr"]}
                                for r in g.tabla_subgrupos()])
            st.dataframe(tab.style.format({"Prevalencia": "{:.2f}", "Falsos negativos": "{:.0%}", "Falsos positivos": "{:.0%}"})
                         .highlight_max(subset=["Falsos negativos", "Falsos positivos"], color="#f4c7c3"),
                         hide_index=True, width="stretch")
            st.markdown("\n".join(f"- {x}" for x in g.hallazgos()))
            st.caption("Reporte completo: reports/fairness.md (incluye equalized_odds_difference de fairlearn).")

VISTAS = {"A": vista_a, "B": vista_b, "C": vista_c, "D": vista_d}

def render(pid, fila, variante):
    s = estado.resultado(pid)
    if not s:
        st.info("Todavía no hay una predicción para este paciente. El médico la ejecuta en la pantalla **Médico**, "
                "después de revisar los datos que envió el paciente.")
        return
    st.caption(f"{fila['nombre']} · {pid}")
    VISTAS[variante](pid, s)
