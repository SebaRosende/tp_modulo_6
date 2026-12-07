"""Resumen de la historia clínica completa. Flujo fijo: tool `obtener_historia_clinica` -> skill
`resumen-historia-clinica` -> LLM -> verificación -> encabezado armado por código. El resumen solo se muestra: no se
guarda en la base ni se agrega al historial."""
import datetime
import json
import re

from src import herramientas, llm, skills

SKILL = "resumen-historia-clinica"
SEXO = {"F": "Femenino", "M": "Masculino"}
_CITA = re.compile(r"\[(N\d+)\]")
_INICIO_PARRAFO = re.compile(r"\d{2}/\d{2}/\d{4}:")


class HistoriaError(RuntimeError):
    """El resumen no pudo generarse o no pasó la verificación."""


def _fecha(iso):
    a, m, d = str(iso)[:10].split("-")
    return f"{d}/{m}/{a}"


def _secciones(cuerpo):
    """[(titulo | None, contenido)] según los títulos `### `; None agrupa el texto previo al primer título."""
    out, titulo, lineas = [], None, []
    for linea in cuerpo.splitlines():
        if linea.startswith("### "):
            out.append((titulo, "\n".join(lineas)))
            titulo, lineas = linea[4:].strip(), []
        else:
            lineas.append(linea)
    out.append((titulo, "\n".join(lineas)))
    return out


def normalizar(cuerpo):
    """Formato de párrafos uniforme antes de verificar y mostrar: quita espacios finales (saltos duros de markdown) y
    deja una línea en blanco antes de cada título y de cada párrafo que empieza con fecha. Algunos modelos separan los
    párrafos con un solo salto de línea; sin esto, la sección entera se contaría (y vería) como un único párrafo."""
    out = []
    for linea in (l.rstrip() for l in cuerpo.strip().splitlines()):
        if out and out[-1] and (linea.startswith("### ") or _INICIO_PARRAFO.match(linea)):
            out.append("")
        out.append(linea)
        if linea.startswith("### "):
            out.append("")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _parrafos(contenido):
    return [p.strip() for p in re.split(r"\n\s*\n", contenido) if p.strip()]


def _palabras(parrafo):
    return len(_CITA.sub("", parrafo).split())


def verificar_resumen(cuerpo, historia, skill):
    """Chequeos sobre lo que la skill pide y se puede comprobar sin otro LLM. Devuelve {chequeo: bool, ..., "ok"}."""
    esperadas = [s.strip() for s in skill.meta["secciones"].split("|")]
    secs = _secciones(cuerpo)
    fechas = {n["nota_id"]: n["fecha"] for n in historia["notas"]}
    citadas = set(_CITA.findall(cuerpo))
    limite = {esperadas[0]: int(skill.meta["max_palabras_sintesis"])}

    def cronologico():
        for titulo, contenido in secs:
            if titulo in esperadas[1:]:
                ids = list(dict.fromkeys(i for i in _CITA.findall(contenido) if i in fechas))
                if [fechas[i] for i in ids] != sorted(fechas[i] for i in ids):
                    return False
        return True

    checks = {
        "secciones_en_orden": [t for t, _ in secs if t is not None] == esperadas,
        "sin_texto_fuera_de_secciones": not secs[0][1].strip(),
        "sin_datos_del_encabezado": not re.search(r"^#{1,2} ", cuerpo, re.M)
                                    and historia["paciente"]["nombre"].lower() not in cuerpo.lower(),
        "citas_del_paciente": citadas <= set(fechas),
        "todas_las_notas_citadas": set(fechas) <= citadas,
        "orden_cronologico": cronologico(),
        "largo_de_parrafos": all(_palabras(p) <= limite.get(t, int(skill.meta["max_palabras_parrafo"]))
                                 for t, c in secs if t in esperadas for p in _parrafos(c)),
        "sintesis_un_parrafo": all(len(_parrafos(c)) == 1 for t, c in secs if t == esperadas[0]),
    }
    checks["ok"] = all(checks.values())
    return checks


def _encabezado(skill, historia, hoy):
    p, notas = historia["paciente"], historia["notas"]
    return skill.recurso("encabezado.md").format(
        fecha=_fecha(hoy.isoformat()), nombre=p["nombre"], paciente_id=p["paciente_id"],
        sexo=SEXO.get(p["sexo"], p["sexo"]), edad=p["edad"], cantidad=len(notas),
        desde=_fecha(notas[0]["fecha"]), hasta=_fecha(notas[-1]["fecha"])).strip()


def resumir_historia(paciente_id, hoy=None):
    if not llm.disponible():
        raise HistoriaError("Para generar el resumen de la historia, configurá LLM_API_KEY.")
    tools = {t.name: t for t in herramientas.tools_para(paciente_id)}
    historia = tools["obtener_historia_clinica"].invoke({})
    if historia["paciente"] is None:
        raise HistoriaError(f"No existe el paciente {paciente_id}.")
    if not historia["notas"]:
        raise HistoriaError("El paciente no tiene notas clínicas para resumir.")

    skill = skills.cargar(SKILL)
    prompt = ("NOTAS CLÍNICAS DEL PACIENTE (JSON, en orden cronológico):\n"
              + json.dumps(historia["notas"], ensure_ascii=False, indent=1)
              + "\n\nRedactá el cuerpo del resumen siguiendo las instrucciones.")
    try:
        cuerpo = llm.invocar(prompt, sistema=skill.instrucciones)
    except Exception as exc:
        raise HistoriaError(f"No se pudo generar el resumen con {llm.modelo_nombre()} ({type(exc).__name__}). "
                            "Podés reintentar.") from exc
    cuerpo = normalizar(re.sub(r"^```\w*\n|\n?```$", "", (cuerpo or "").strip()))

    verificacion = verificar_resumen(cuerpo, historia, skill)
    if not verificacion["ok"]:
        fallas = ", ".join(k for k, v in verificacion.items() if k != "ok" and not v)
        raise HistoriaError(f"El resumen del LLM no pasó la verificación ({fallas}). Podés reintentar.")

    encabezado = _encabezado(skill, historia, hoy or datetime.date.today())
    return {"texto": f"{encabezado}\n\n{cuerpo}", "encabezado": encabezado, "cuerpo": cuerpo,
            "notas": [n["nota_id"] for n in historia["notas"]], "verificacion": verificacion,
            "generador": f"llm:{llm.modelo_nombre()} · skill {skill.nombre} v{skill.version}"}
