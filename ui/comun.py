"""Piezas compartidas de la interfaz: estilos (colores por fuente), chips de fuente, pills, gauge y
recursos cacheados. Vocabulario único: Paciente (lo declarado) · Clasificador · Historial (notas) · Falta."""
import html, json, re
import streamlit as st
from src import database, nodes
from src.config import REPORTS, THRESHOLD

CSS = """
<style>
:root{--pat:#9A6400;--ml:#6B45A8;--rag:#1B7A6A;--warn:#B3261E;--ok:#2E7D32;--up:#B4442E;--down:#2A6FB0;--line:#DCE2E6;--muted:#5E6B76;--sunk:#EEF2F4}
@media (prefers-color-scheme:dark){:root{--pat:#E2A940;--ml:#B897F2;--rag:#4FC4AE;--warn:#F2877F;--ok:#7FCB8C;--up:#EE8D72;--down:#7FB4EA;--line:#2B3744;--muted:#95A3B0;--sunk:#1D2833}}
.src{display:inline-block;font-size:12px;font-weight:600;letter-spacing:.02em;text-transform:uppercase;margin-bottom:6px}
.s-pat{color:var(--pat)}.s-ml{color:var(--ml)}.s-rag{color:var(--rag)}.s-warn{color:var(--warn)}
.cite{display:inline-block;font-size:11.5px;font-weight:500;border-radius:6px;padding:0 6px;margin:0 2px;border:1px solid currentColor;white-space:nowrap}
.cite.pat{color:var(--pat)}.cite.ml{color:var(--ml)}.cite.rag{color:var(--rag)}
.pill{display:inline-block;font-size:12px;font-weight:500;border-radius:999px;padding:1px 9px;border:1px solid currentColor;white-space:nowrap}
.pill.ok{color:var(--ok)}.pill.warn{color:var(--warn)}.pill.fix{color:var(--pat)}.pill.pend{color:var(--muted)}
.inf{font-size:11px;font-style:italic;color:var(--muted);margin-left:4px}
.gauge{position:relative;height:10px;border-radius:6px;background:linear-gradient(90deg,var(--down),#d9d9d9 50%,var(--up));margin:8px 0 2px}
.gauge u{position:absolute;top:-4px;bottom:-4px;width:2px;background:currentColor;opacity:.6}
.gauge i{position:absolute;top:-5px;width:4px;height:20px;border-radius:2px;background:currentColor;transform:translateX(-2px)}
.gscale{display:flex;justify-content:space-between;font-size:12px;color:var(--muted)}
.prob{display:flex;align-items:center;gap:10px}.prob b{font-size:34px;font-weight:600;font-variant-numeric:tabular-nums}
.notec{border:1px solid var(--line);border-radius:10px;padding:8px 10px;margin-bottom:8px;font-size:14px}
.notec header{display:flex;justify-content:space-between;font-size:13px;margin-bottom:2px}
.notec header b{color:var(--rag)}
.muted{color:var(--muted)}.note{font-size:13px;color:var(--muted)}
.cm{display:grid;grid-template-columns:auto 1fr 1fr;gap:4px;font-size:13px;align-items:stretch}
.cm .ax{color:var(--muted);font-size:12px;align-self:center}.cm .cell{border:1px solid var(--line);border-radius:8px;padding:6px 8px;text-align:center}
.cm .cell b{display:block;font-size:20px}.cm .cell.bad b{color:var(--warn)}.cm .cell.mine{outline:2px solid var(--ml)}
.wfrow{display:grid;grid-template-columns:210px 1fr 64px;gap:10px;align-items:center;margin:5px 0;font-size:14px}
.wfrow small{display:block;color:var(--muted);font-size:12px}
.track{position:relative;height:14px;background:var(--sunk);border-radius:4px}
.track i{position:absolute;top:0;bottom:0;border-radius:3px}
.track:after{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--muted)}
.rc{display:grid;grid-template-columns:90px 1fr auto;gap:8px;align-items:center;border:1px solid var(--line);border-radius:8px;padding:6px 10px;margin:4px 0}
.kw{font-family:ui-monospace,Consolas,monospace;font-size:12px;color:var(--ml);font-weight:600}
.surr li.hit{font-weight:600}.surr li.hit:before{content:"▶ ";color:var(--ml)}
.chat-a,.chat-p,.chat-v{padding:8px 12px;border-radius:12px;margin:6px 0;max-width:85%;font-size:15px}
.chat-a{background:var(--sunk)}.chat-p{margin-left:auto;background:color-mix(in srgb,var(--pat) 16%,transparent)}
.chat-v{background:color-mix(in srgb,var(--warn) 12%,transparent);border:1px solid color-mix(in srgb,var(--warn) 40%,transparent)}
.paper h4{margin:14px 0 4px}
</style>"""

def css():
    st.markdown(CSS, unsafe_allow_html=True)

def cap(s):
    """Primera letra en mayúscula sin tocar el resto (str.capitalize() rompe «SpO₂», «°C», «EPOC»)."""
    s = str(s); return s[:1].upper() + s[1:]

def h(t):
    return html.escape(str(t), quote=False)

PILL = {"ok": '<span class="pill ok">válido</span>', "corregido": '<span class="pill fix">corregido</span>',
        "faltante": '<span class="pill warn">falta</span>', "error": '<span class="pill warn">inválido</span>'}

def pill(estado):
    return PILL.get(estado, f'<span class="pill pend">{h(estado)}</span>')

def chip(s):
    if s == "P": return '<span class="cite pat">Paciente</span>'
    if s == "M": return '<span class="cite ml">Clasificador</span>'
    if s == "H": return '<span class="cite rag">Historial: sin resultados</span>'
    return f'<span class="cite rag">{h(s)}</span>'

def con_chips(texto):
    """Escapa el texto y convierte cada cita [N002] en un chip de fuente."""
    return re.sub(r"\[(N\d+)\]", lambda m: chip(m.group(1)), h(texto))

def fmt(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")

def gauge(p):
    return (f'<div class="gauge"><u style="left:{THRESHOLD*100}%"></u><i style="left:{p*100}%"></i></div>'
            f'<div class="gscale"><span>0</span><span>umbral {fmt(THRESHOLD)}</span><span>1</span></div>')

def verdict(p):
    return '<span class="pill warn">Por encima del umbral</span>' if p >= THRESHOLD else '<span class="pill ok">Por debajo del umbral</span>'

def note_card(n):
    generador = f' · {h(n["generador"])}' if n.get("generador") else ""
    return (f'<div class="notec"><header><b>{h(n["nota_id"])}</b>'
            f'<span>{h(n["fecha"])}{generador}</span></header>'
            f'<span>{h(n["tipo"]).capitalize()}. {h(n["texto"])}</span></div>')

def html_block(s):
    st.markdown(s, unsafe_allow_html=True)

# ---------- recursos cacheados ----------
@st.cache_resource(show_spinner="Cargando modelo…")
def bundle():
    return nodes.bundle()

@st.cache_resource(show_spinner="Calculando explicaciones globales…")
def global_expl():
    from src.global_explain import Global
    return Global(bundle())

@st.cache_data
def pacientes():
    return database.list_patients()

@st.cache_data
def metricas():
    return json.loads((REPORTS / "metricas_modelo.json").read_text(encoding="utf-8"))

# ---------- resumen: secciones ----------
SECCIONES = ["1. Declarado por el paciente", "2. Resultado del clasificador", "3. Antecedentes recuperados", "4. Información faltante"]

def secciones(resumen):
    """Parte el resumen (plantilla o LLM) en sus 4 secciones obligatorias -> {número: texto}."""
    partes, actual = {}, None
    for linea in resumen.splitlines():
        m = re.match(r"^\s*#*\s*\**\s*([1-4])\.\s", linea)
        if m:
            actual = int(m.group(1)); partes[actual] = []; continue
        if actual and not linea.strip().startswith("_Este resumen"):
            partes[actual].append(linea)
    return {k: "\n".join(v).strip() for k, v in partes.items()}

def confusion_html(m, positivo):
    """Matriz de confusión (dict de Global.confusion) marcando la columna en la que cae este paciente."""
    col = "p" if positivo else "n"
    cell = lambda v, lab, bad, c: (f'<div class="cell {"bad" if bad else ""} {"mine" if c == col else ""}"><b>{v}</b>'
                                   f'<span>{lab}</span></div>')
    f2 = lambda v: "–" if v is None else fmt(v)
    nota = (f"De cada 100 pacientes con esta predicción, {round((m['vpp'] or 0) * 100)} tuvieron neumonía."
            if positivo else f"En esa columna están los {m['fn']} falsos negativos del test.")
    return (f'<div class="cm"><span></span><span class="ax">Predice neumonía</span><span class="ax">Predice no</span>'
            f'<span class="ax">Tuvo neumonía</span>{cell(m["tp"], "verdaderos positivos", 0, "p")}{cell(m["fn"], "falsos negativos", 1, "n")}'
            f'<span class="ax">No tuvo</span>{cell(m["fp"], "falsos positivos", 1, "p")}{cell(m["tn"], "verdaderos negativos", 0, "n")}</div>'
            f'<p class="note" style="margin-top:6px">Sensibilidad <b>{f2(m["sensibilidad"])}</b> · Especificidad <b>{f2(m["especificidad"])}</b> · '
            f'VPP <b>{f2(m["vpp"])}</b> · n = {m["n"]}</p>'
            f'<p class="note">El recuadro marca la columna de este paciente. {nota}</p>')

def descripcion_modelo():
    m = metricas(); hp = m.get("mejores_hiperparametros", {})
    prof = hp.get("rf__max_depth") or "sin límite"
    t = m["test_random_forest"]
    return (f"RandomForest ({hp.get('rf__n_estimators', '?')} árboles, profundidad {prof}) · {m['dataset']['n_total']} consultas "
            f"sintéticas · test n = {m['dataset']['n_test']} · AUC {fmt(t['roc_auc'])} · F1 {fmt(t['f1'])}")
