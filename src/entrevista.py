"""Entrevista guiada por chat (pantalla Paciente · B). Pregunta de a un dato, valida cada respuesta y repregunta si
algo no cierra (valor fuera de rango con sugerencia, respuesta ambigua, "no sé").

Es determinística (reglas, sin LLM) a propósito: la acción que toma en cada turno es verificable y testeable
(tests/test_entrevista.py). Produce la misma ficha que el formulario: datos para el modelo + extra + correcciones."""
import re, unicodedata
from src.config import LABELS, RANGES, REQUIRED, UNITS
from src.nodes import sugerencia

BIENVENIDA = "Hola. Te hago unas preguntas para que el equipo médico tenga tu información antes de verte. No doy diagnósticos."
# (campo, tipo, pregunta)
PREGUNTAS = [
    ("motivo", "texto", "Contame con tus palabras qué te pasa y desde cuándo."),
    ("temperatura", "num", "¿Cuánto marcó el termómetro?"),
    ("spo2", "num", "Si tenés oxímetro de dedo, ¿qué valor muestra en reposo?"),
    ("fr", "num", "¿Podés contar tus respiraciones durante 30 segundos? Decime el número multiplicado por 2."),
    ("fc", "num", "¿Podés contar tus latidos durante 30 segundos? Decime el número multiplicado por 2."),
    ("tos_productiva", "tri", "¿La tos es con flema?"),
    ("disnea", "tri", "¿Sentís falta de aire?"),
    ("dolor_pleuritico", "tri", "¿Te duele el pecho al respirar hondo?"),
    ("epoc", "tri", "¿Tenés EPOC o enfisema?"),
    ("medicacion", "texto", "¿Tomás alguna medicación habitual? Si no, decime «ninguna»."),
    ("alergias", "alergia", "¿Sos alérgico/a a algún medicamento?"),
]
CIERRE = "Listo. Tu información ya está en la ficha para el equipo médico. Podés enviarla."

def _norm(t):
    t = unicodedata.normalize("NFD", t.lower().strip())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")

def _no_se(t):
    n = _norm(t)
    return any(x in n for x in ("no se", "nose", "no lo se", "no puedo", "no tengo", "no lo puedo", "ni idea", "no lo pude"))

def _si(t):
    return re.match(r"^(si|s|sip|claro|obvio|afirmativo)\b", _norm(t)) is not None

def _no(t):
    return re.match(r"^(no|n|nop|nunca|para nada)\b", _norm(t)) is not None and not _no_se(t)

def _numero(t):
    m = re.search(r"-?\d+(?:[.,]\d+)?", t)
    return float(m.group(0).replace(",", ".")) if m else None

def _fmt(v):
    return f"{v:g}".replace(".", ",")

def nuevo(paciente):
    """paciente: fila de pacientes.csv (edad y sexo vienen del registro del paciente identificado)."""
    return {"i": 0, "pendiente": None, "fin": False, "correcciones": [],
            "datos": {"edad": float(paciente["edad"]), "sexo": paciente["sexo"]}, "extra": {},
            "msgs": [("a", BIENVENIDA), ("a", PREGUNTAS[0][2])]}

def opciones(e):
    """Respuestas rápidas sugeridas para el turno actual."""
    if e["fin"]:
        return []
    if e["pendiente"]:
        return ["Sí", "No"]
    campo, tipo, _ = PREGUNTAS[e["i"]]
    if tipo == "tri":
        return ["Sí", "No", "No sé"]
    if tipo == "num":
        return ["No lo puedo medir"]
    if tipo == "alergia":
        return ["Ninguna", "No sé"]
    return []

def _avanzar(e, msg_prev=None):
    if msg_prev:
        e["msgs"].append(("a", msg_prev))
    e["i"] += 1
    if e["i"] >= len(PREGUNTAS):
        e["fin"] = True; e["msgs"].append(("a", CIERRE))
    else:
        e["msgs"].append(("a", PREGUNTAS[e["i"]][2]))

def responder(e, texto):
    """Procesa una respuesta del paciente y devuelve el estado actualizado (lo modifica en el lugar)."""
    texto = (texto or "").strip()
    if not texto or e["fin"]:
        return e
    e["msgs"].append(("p", texto))
    campo, tipo, _ = PREGUNTAS[e["i"]]
    # Confirmación de una sugerencia de corrección pendiente
    if e["pendiente"]:
        p = e["pendiente"]
        if _si(texto):
            e["datos"][campo] = p["sug"]; e["pendiente"] = None
            e["correcciones"].append({"campo": campo, "original": _fmt(p["original"]), "valor": _fmt(p["sug"]), "por": "paciente"})
            _avanzar(e, f"Perfecto, registro {_fmt(p['sug'])} {UNITS[campo]}.")
        else:
            e["pendiente"] = None
            e["msgs"].append(("v", f"Entonces, ¿cuál es el valor correcto? Tiene que estar entre {RANGES[campo][0]:g} y {RANGES[campo][1]:g} {UNITS[campo]}."))
        return e
    if tipo == "num":
        if _no_se(texto):
            e["datos"][campo] = None
            extra = " Sin este dato el clasificador no se ejecuta hasta que el equipo lo tome." if campo in REQUIRED else ""
            _avanzar(e, f"No hay problema, lo marco como dato faltante para que el médico lo tome.{extra}")
            return e
        n = _numero(texto)
        if n is None:
            e["msgs"].append(("v", "No entendí el número. Escribilo con cifras (por ejemplo 37,5) o decime «no lo puedo medir»."))
            return e
        lo, hi = RANGES[campo]
        if not lo <= n <= hi:
            sug = sugerencia(campo, n)
            if sug is not None:
                e["pendiente"] = {"original": n, "sug": sug}
                e["msgs"].append(("v", f"Ese valor está fuera de rango ({lo:g}–{hi:g} {UNITS[campo]}). ¿Quisiste decir {_fmt(sug)} {UNITS[campo]}?"))
            else:
                e["msgs"].append(("v", f"Ese valor está fuera de rango ({lo:g}–{hi:g} {UNITS[campo]}). ¿Podés revisarlo?"))
            return e
        e["datos"][campo] = n; _avanzar(e)
        return e
    if tipo == "tri":
        if _no_se(texto): e["datos"][campo] = None; _avanzar(e, "Lo marco como «no sé».")
        elif _si(texto): e["datos"][campo] = True; _avanzar(e)
        elif _no(texto): e["datos"][campo] = False; _avanzar(e)
        else: e["msgs"].append(("v", "Respondé «sí», «no» o «no sé», por favor."))
        return e
    if tipo == "alergia":
        if _no_se(texto):
            e["extra"]["alergias"] = ""
            _avanzar(e, "Lo marco como dato faltante para que el médico lo pregunte.")
        else:
            e["extra"]["alergias"] = "Ninguna" if (_no(texto) or _norm(texto).startswith("ninguna")) else texto
            _avanzar(e)
        return e
    # texto libre
    if campo == "motivo":
        e["extra"]["motivo"] = texto
        e["extra"]["fiebre"] = True if re.search(r"fiebre|febr|temperatura", _norm(texto)) else None
    else:
        e["extra"][campo] = "Ninguna" if (_no(texto) or _norm(texto).startswith("ninguna")) else texto
    _avanzar(e)
    return e

def ficha(e):
    """Estado de la entrevista -> ficha para el médico (mismo formato que el formulario)."""
    d = {k: e["datos"].get(k) for k in ("edad", "sexo", "temperatura", "spo2", "fr", "fc",
                                         "tos_productiva", "disnea", "dolor_pleuritico", "epoc")}
    return {"datos": d, "extra": dict(e["extra"]), "correcciones": list(e["correcciones"]), "origen": "chat"}

def estado_campos(e):
    """Lista para el panel 'Ficha para el médico': (campo, valor, estado)."""
    out = []
    for campo, tipo, _ in PREGUNTAS[: e["i"] + (1 if e["fin"] else 0)]:
        if campo in e["datos"]:
            v = e["datos"][campo]
            corr = next((c for c in e["correcciones"] if c["campo"] == campo), None)
            if v is None: out.append((LABELS.get(campo, campo), "No sé / sin medir", "faltante"))
            elif corr: out.append((LABELS.get(campo, campo), f"{corr['valor']} (escribió {corr['original']})", "corregido"))
            else: out.append((LABELS.get(campo, campo), ("sí" if v else "no") if isinstance(v, bool) else _fmt(v), "ok"))
        elif campo in e["extra"]:
            v = e["extra"][campo]
            nombre = {"motivo": "Motivo", "medicacion": "Medicación", "alergias": "Alergias"}[campo]
            out.append((nombre, v or "No sé", "faltante" if (campo == "alergias" and not v) else "ok"))
    return out
