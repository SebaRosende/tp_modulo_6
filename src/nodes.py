"""Nodos del flujo. Cada nodo recibe el estado (dict) y devuelve SOLO las claves que cambia (estilo LangGraph).
Los mismos nodos los usa el grafo de LangGraph (src/graph.py) y el ejecutor secuencial (src/pipeline.py)."""
import re
from typing import TypedDict
from src import explain, llm, ml
from src.config import LABELS, MEASURED_OPTIONAL, OPTIONAL, RANGES, REQUIRED, THRESHOLD, UNITS
from src.rag import NotasRetriever

class Estado(TypedDict, total=False):
    paciente_id: str; datos: dict; extra: dict; correcciones: list; usar_llm: bool
    errores: list; sugerencias: dict; validacion: list
    faltantes_req: list; faltantes_med: list; faltantes_opc: list; faltantes_extra: list
    probabilidad: float; clase: str; explicacion: dict
    notas: list; notas_descartadas: list; rag: dict
    resumen: str; generador: str; verificacion: dict; respuesta: str; ruta: str; consulta_id: int

_RET, _BUNDLE = None, None
def retriever():
    global _RET
    _RET = _RET or NotasRetriever(); return _RET

def reset_retriever():
    global _RET
    _RET = None

def bundle():
    global _BUNDLE
    _BUNDLE = _BUNDLE or ml.load(); return _BUNDLE

# 0) Utilidades de validación (también las usa la interfaz, campo por campo) -----------------------------------------
def parse_num(v):
    """'38,6' -> 38.6 · '' / None -> None · texto no numérico -> ValueError."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    return float(str(v).strip().replace(",", "."))

def sugerencia(k, v):
    """Corrección probable de un valor fuera de rango (coma corrida: 3,76 -> 37,6 °C; 376 -> 37,6 °C)."""
    if k != "temperatura" or v is None:
        return None
    lo, hi = RANGES[k]
    for cand in (v * 10, v / 10):
        if lo <= cand <= hi:
            return round(cand, 1)
    return None

def validar_campo(k, v):
    """Estado de un campo numérico: ok | falta | error (con mensaje y sugerencia opcional)."""
    try:
        n = parse_num(v)
    except ValueError:
        return {"estado": "error", "msg": "Ingresá un número.", "valor": None, "sug": None}
    if n is None:
        return {"estado": "falta", "msg": "Si no lo podés medir, dejalo vacío.", "valor": None, "sug": None}
    if k in RANGES:
        lo, hi = RANGES[k]
        if not lo <= n <= hi:
            return {"estado": "error", "msg": f"Fuera de rango plausible ({lo:g}–{hi:g} {UNITS[k]}).", "valor": n,
                    "sug": sugerencia(k, n)}
    return {"estado": "ok", "msg": "", "valor": n, "sug": None}

# 1) Validar ---------------------------------------------------------------------------------------------------
def validar(s):
    d, extra = s["datos"], s.get("extra") or {}
    errores, sugs, validacion = [], {}, []
    falt_req = [k for k in REQUIRED if d.get(k) in (None, "")]
    falt_med = [k for k in MEASURED_OPTIONAL if d.get(k) in (None, "")]
    falt_opc = [k for k in OPTIONAL if d.get(k) is None]
    falt_extra = ["alergias"] if "alergias" in extra and not str(extra.get("alergias") or "").strip() else []
    if d.get("sexo") not in (None, "", "F", "M"):
        errores.append("sexo debe ser 'F' o 'M'")
    for k, (lo, hi) in RANGES.items():
        v = d.get(k)
        if v in (None, ""):
            continue
        try:
            n = float(v)
        except (TypeError, ValueError):
            errores.append(f"{LABELS[k]} no es un número: {v}"); continue
        if not lo <= n <= hi:
            sug = sugerencia(k, n)
            errores.append(f"{LABELS[k]} fuera de rango plausible ({lo:g}-{hi:g}): {n:g}" +
                           (f" (¿quisiste decir {sug:g} {UNITS[k]}?)" if sug else ""))
            if sug: sugs[k] = sug
    # Estado por campo (lo muestra el médico: válido / corregido / falta)
    corr = {c["campo"]: c for c in (s.get("correcciones") or [])}
    for k in REQUIRED + MEASURED_OPTIONAL + OPTIONAL + falt_extra:
        if k in corr:
            c = corr[k]; quien = "el profesional" if c.get("por") == "profesional" else "el paciente"
            nota = (f"faltaba; {quien} lo completó: {c['valor']}" if c["original"] in ("sin dato", "No sé", "") else
                    f"se ingresó {c['original']}; {quien} confirmó {c['valor']}")
            validacion.append({"campo": LABELS[k], "estado": "corregido", "nota": nota})
        elif k in falt_req + falt_med + falt_opc + falt_extra:
            validacion.append({"campo": LABELS[k], "estado": "faltante",
                               "nota": "obligatorio" if k in falt_req else "respondió “No sé” o no lo pudo medir"})
    ruta = "pedir_datos" if (falt_req or errores) else "predecir"
    out = {"errores": errores, "sugerencias": sugs, "validacion": validacion, "faltantes_req": falt_req,
           "faltantes_med": falt_med, "faltantes_opc": falt_opc, "faltantes_extra": falt_extra, "ruta": ruta}
    if ruta == "pedir_datos":
        partes = []
        if falt_req: partes.append("Faltan datos obligatorios: " + ", ".join(LABELS[k] for k in falt_req) + ".")
        if errores: partes.append("Datos inválidos: " + "; ".join(errores) + ".")
        out["respuesta"] = " ".join(partes) + " No se ejecutó el modelo. ¿Podés completarlos o corregirlos?"
    return out

# 2) Predecir + explicar ---------------------------------------------------------------------------------------
def predecir(s):
    b, d = bundle(), s["datos"]
    p = ml.predict_proba(b, d)
    return {"probabilidad": p, "clase": "positivo" if p >= THRESHOLD else "negativo", "explicacion": explain.explicar(b, d)}

# 3) Recuperar antecedentes (RAG restringido al paciente) -----------------------------------------------------------
def recuperar(s):
    r = retriever().buscar_detalle(s["paciente_id"])
    return {"notas": r["recuperadas"], "notas_descartadas": r["descartadas"],

            "rag": {k: r[k] for k in ("consulta", "umbral", "k", "indexadas", "filtro", "backend")}}

# 3b) Revisar la evidencia (agente) ----------------------------------------------------------------------------------
def usar_agente(s):
    """El agente corre siempre que se use el LLM; sin LLM el flujo sigue con la búsqueda léxica."""
    return bool(s.get("usar_llm")) and llm.disponible()

def revisar_evidencia(s):
    """Nodo con agente (src/agente.py): el LLM decide qué notas son evidencia y si hace falta la historia completa.
    Las notas que no elige pasan a `notas_descartadas`, así el verificador rechaza cualquier cita a ellas. Si el agente
    falla, se mantiene lo que trajo la búsqueda léxica y queda registrado por qué."""
    from src import agente
    try:
        r = agente.revisar(s["paciente_id"])
    except Exception as e:
        return {"rag": {**s["rag"], "agente": {"decidio": False, "error": f"{type(e).__name__}: {e}"[:300],
                                               "traza": getattr(e, "traza", [])}}}
    todas = {n["nota_id"]: n for n in s["notas"] + s["notas_descartadas"]}   # todas las notas del paciente
    elegidas = [p["nota_id"] for p in r["pertinentes"] if p["nota_id"] in todas]
    return {"notas": [todas[i] for i in elegidas],
            "notas_descartadas": [n for i, n in todas.items() if i not in elegidas],
            "rag": {**s["rag"], "agente": r}}

# 4) Resumen ---------------------------------------------------------------------------------------------------
def _sn(v):
    return "No sé" if v is None else ("sí" if v else "no")

def _num(v, u):
    return "sin dato" if v in (None, "") else f"{v:g} {u}"

def _fmt_decl(d, extra=None, validacion=None):
    e = extra or {}
    t = []
    if e.get("motivo"): t.append(f"Motivo: «{e['motivo'].strip()}».")
    t.append(f"{d['sexo']}, {d['edad']:g} años. Temperatura {_num(d.get('temperatura'), '°C')}, "
             f"SpO₂ {_num(d.get('spo2'), '%')}, FR {_num(d.get('fr'), '/min')}, FC {_num(d.get('fc'), '/min')}.")
    sint = f"Tos productiva: {_sn(d.get('tos_productiva'))}; disnea: {_sn(d.get('disnea'))}; " \
           f"dolor pleurítico: {_sn(d.get('dolor_pleuritico'))}; EPOC: {_sn(d.get('epoc'))}"
    if "fiebre" in e: sint += f"; fiebre referida: {_sn(e.get('fiebre'))}"
    t.append(sint + ".")
    if e.get("medicacion"): t.append(f"Medicación habitual: {e['medicacion'].strip()}.")
    if "alergias" in e: t.append(f"Alergias a medicamentos: {e['alergias'].strip() or 'No sé'}.")
    corr = [v for v in (validacion or []) if v["estado"] == "corregido"]
    if corr: t.append("Datos corregidos: " + "; ".join(f"{v['campo']}: {v['nota']}" for v in corr) + ".")
    return " ".join(t)

def _bloques(s):
    """Hechos estructurados que el resumen debe respetar (también los recibe el LLM)."""
    ex = s["explicacion"]
    factores = "; ".join(f"{f['variable']} = {f['valor']} ({f['efecto']} la probabilidad, {f['contribucion']:+.2f})" for f in ex["factores"])
    notas = [f"[{n['nota_id']}] ({n['fecha']}, {n['tipo']}) {n['texto']}" for n in s["notas"]]
    faltan = [LABELS[k] for k in s.get("faltantes_med", []) + s["faltantes_opc"] + s.get("faltantes_extra", [])]
    sin_modelo = [LABELS[k] for k in s.get("faltantes_med", []) + s["faltantes_opc"]]
    return {"decl": _fmt_decl(s["datos"], s.get("extra"), s.get("validacion")), "prob": f"{s['probabilidad']:.2f}",
            "clase": s["clase"], "umbral": f"{THRESHOLD:.2f}",
            "posicion": "por encima del umbral" if s["probabilidad"] >= THRESHOLD else "por debajo del umbral",
            "factores": factores, "metodo": ex["metodo"], "notas": notas, "faltan": faltan, "imputados": sin_modelo}

def _plantilla(s, B):
    L = ["## Resumen para revisión profesional (preconsulta · uso académico · historias simuladas)",
         f"**Paciente:** {s['paciente_id']}", "",
         "### 1. Declarado por el paciente", B["decl"], "",
         "### 2. Resultado del clasificador (modelo de ML)",
         f"Probabilidad estimada de neumonía: **{B['prob']}** → clase **{B['clase']}**, {B['posicion']} ({B['umbral']}).",
         f"Factores principales ({B['metodo']}): {B['factores']}."]
    if B["imputados"]:
        L.append(f"Sin contar con: {', '.join(B['imputados'])} (el modelo usó la mediana de entrenamiento; "
                 "ese aporte no equivale a una medición).")
    L += ["", "### 3. Antecedentes recuperados (notas del paciente)"]
    L += [f"- {n}" for n in B["notas"]] if B["notas"] else ["No se encontraron antecedentes relevantes en las notas de este paciente."]
    L += ["", "### 4. Información faltante",
          ("- " + "\n- ".join(B["faltan"])) if B["faltan"] else "No se detectaron datos faltantes.", "",
          "_Este resumen no constituye un diagnóstico: es un apoyo para la revisión del profesional._"]
    return "\n".join(L)

def _prompt(s, B):
    return f"""Sos un asistente que prepara un resumen de preconsulta para un profesional médico. Usá EXCLUSIVAMENTE los datos de abajo.
No inventes datos, no diagnostiques. Estructura obligatoria (títulos en este orden): "1. Declarado por el paciente",
"2. Resultado del clasificador", "3. Antecedentes recuperados", "4. Información faltante".
Reglas: (a) reproducí exactamente la probabilidad {B['prob']} y la clase {B['clase']}; (b) citá cada nota con su identificador entre
corchetes, p. ej. [N002], y no cites ningún otro; (c) si no hay notas, escribí "No se encontraron antecedentes relevantes";
(d) en "Información faltante" nombrá cada dato faltante; si no hay, escribí "No se detectaron datos faltantes";
(e) si una oración combina lo declarado con una nota (p. ej. mismo lado del dolor y de una neumonía previa), terminala con "(inferencia)".
DATOS DECLARADOS: {B['decl']}
CLASIFICADOR: probabilidad {B['prob']}, clase {B['clase']}, {B['posicion']} {B['umbral']}. Factores ({B['metodo']}): {B['factores']}
DATOS QUE EL MODELO NO TUVO (imputados): {', '.join(B['imputados']) if B['imputados'] else 'ninguno'}
NOTAS RECUPERADAS: {chr(10).join(B['notas']) if B['notas'] else 'ninguna'}
DATOS FALTANTES: {', '.join(B['faltan']) if B['faltan'] else 'ninguno'}"""

def resumir(s):
    B = _bloques(s)
    if s.get("usar_llm") and llm.disponible():
        try:
            return {"resumen": llm.invocar(_prompt(s, B)), "generador": f"llm:{llm.modelo_nombre()}"}
        except Exception as e:                      # servicio caído: degradar a plantilla, no fallar
            return {"resumen": _plantilla(s, B), "generador": f"plantilla (LLM falló: {type(e).__name__})"}
    return {"resumen": _plantilla(s, B), "generador": "plantilla"}

# 5) Verificar el resumen contra el estado ---------------------------------------------------------------------------
def verificar(s):
    B, t = _bloques(s), s["resumen"]
    citadas = set(re.findall(r"\[(N\d+)\]", t))
    permitidas = {n["nota_id"] for n in s["notas"]}
    descartadas = {n["nota_id"] for n in s.get("notas_descartadas", [])}
    v = {"probabilidad_reproducida": B["prob"] in t.replace(",", "."),
         "clase_reproducida": B["clase"] in t.lower(),
         "citas_solo_notas_recuperadas_del_paciente": citadas <= permitidas and (not permitidas or bool(citadas)),
         "sin_citas_a_notas_descartadas": not (citadas & descartadas),
         "sin_antecedentes_declarado": bool(permitidas) or "no se encontraron antecedentes" in t.lower(),
         "faltantes_mencionados": all(f.lower() in t.lower() for f in B["faltan"])}
    v["ok"] = all(v.values())
    out = {"verificacion": v}
    if not v["ok"] and s["generador"].startswith("llm"):   # el LLM no cumplió: se reemplaza por la plantilla verificable
        out.update(resumen=_plantilla(s, B), generador="plantilla (fallback tras verificación fallida)")
        out["verificacion"] = {**v, "ok": False, "corregido_con_plantilla": True}
    out["respuesta"] = out.get("resumen", t)
    return out
