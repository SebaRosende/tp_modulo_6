"""Nota de preconsulta: borrador redactado por el LLM con la skill `nota-clinica-consulta`, verificado, editable por el
profesional y guardado en el historial solo cuando el profesional lo decide (una nota por consulta).

Flujo: datos de la consulta + revisión del profesional -> skill -> LLM -> verificación -> borrador editable ->
el profesional guarda -> encabezado armado por código + cuerpo -> SQLite. La nota guardada queda disponible para el RAG
y el agente en las consultas siguientes."""
import datetime
import re

from src import database, historia, llm, nodes, skills
from src.config import THRESHOLD

SKILL = "nota-clinica-consulta"
INCORRECTA = "Predicción marcada como incorrecta"
_CITA = re.compile(r"\[(N\d+)\]")


class NotaError(RuntimeError):
    """El borrador no pudo generarse o la nota no pudo guardarse."""


def _revision_txt(review):
    if (review or {}).get("estado") != INCORRECTA:
        return "El profesional no marcó observaciones."
    com = (review or {}).get("comentario")
    return "El profesional marcó la predicción como incorrecta." + (f' Comentario: "{com}"' if com else " Sin comentario.")


def _prompt(state, review):
    B = nodes._bloques(state)
    notas = "\n".join(B["notas"]) if B["notas"] else "ninguna"
    return f"""DATOS DE LA PRECONSULTA
Motivo y datos declarados: {B['decl']}
Estimación del clasificador: probabilidad {B['prob']}, clase {B['clase']}, {B['posicion']} {B['umbral']}. Factores ({B['metodo']}): {B['factores']}
Datos que el modelo no tuvo (imputados): {', '.join(B['imputados']) if B['imputados'] else 'ninguno'}
Notas de evidencia (las únicas que podés citar):
{notas}
Datos faltantes: {', '.join(B['faltan']) if B['faltan'] else 'ninguno'}
Revisión del profesional: {_revision_txt(review)}

Redactá el cuerpo de la nota siguiendo las instrucciones."""


def verificar(cuerpo, state, review, skill=None):
    """Controles de contenido (los mismos del resumen: probabilidad, clase, citas permitidas, faltantes) y de formato
    (secciones, largo, sin datos del encabezado, revisión del profesional registrada). Devuelve {control: bool, "ok"}."""
    skill = skill or skills.cargar(SKILL)
    esperadas = [s.strip() for s in skill.meta["secciones"].split("|")]
    contenido = nodes.verificar({**state, "resumen": cuerpo, "generador": "nota"})["verificacion"]
    contenido = {k: v for k, v in contenido.items() if k not in ("ok", "corregido_con_plantilla")}
    secs = historia._secciones(cuerpo)
    por_titulo = {t: c for t, c in secs if t}
    revision = por_titulo.get(esperadas[-1], "").lower()
    rev = review or {}
    if rev.get("estado") == INCORRECTA:
        revision_ok = "incorrecta" in revision and (not rev.get("comentario") or rev["comentario"].lower() in revision)
    else:
        revision_ok = "sin observaciones" in revision
    paciente = database.get_patient(state["paciente_id"]) or {}
    maximo = int(skill.meta["max_palabras_seccion"])
    checks = {
        **contenido,
        "secciones_en_orden": [t for t, _ in secs if t is not None] == esperadas,
        "sin_texto_fuera_de_secciones": not secs[0][1].strip(),
        "sin_datos_del_encabezado": not re.search(r"^#{1,2} ", cuerpo, re.M)
                                    and str(paciente.get("nombre", "\0")).lower() not in cuerpo.lower(),
        "largo_de_secciones": all(len(_CITA.sub("", c).split()) <= maximo for t, c in secs if t in esperadas),
        "revision_del_profesional": revision_ok,
    }
    checks["ok"] = all(checks.values())
    return checks


def generar_borrador(state, review=None):
    """Pide el borrador al LLM y lo verifica. No guarda nada: el profesional lo revisa, lo edita y decide."""
    if not llm.disponible():
        raise NotaError("Para generar la nota, configurá LLM_API_KEY.")
    skill = skills.cargar(SKILL)
    try:
        cuerpo = llm.invocar(_prompt(state, review), sistema=skill.instrucciones)
    except Exception as exc:
        raise NotaError(f"No se pudo generar la nota con {llm.modelo_nombre()} ({type(exc).__name__}). "
                        "Podés reintentar.") from exc
    cuerpo = historia.normalizar(re.sub(r"^```\w*\n|\n?```$", "", (cuerpo or "").strip()))
    if not cuerpo:
        raise NotaError("El LLM devolvió una nota vacía. Podés reintentar.")
    return {"cuerpo": cuerpo, "original": cuerpo, "verificacion": verificar(cuerpo, state, review, skill),
            "generador": f"llm:{llm.modelo_nombre()} · skill {skill.nombre} v{skill.version}"}


def encabezado(state, generador, fecha=None):
    skill = skills.cargar(SKILL)
    p = database.get_patient(state["paciente_id"]) or {"nombre": "—", "sexo": "—", "edad": "—"}
    return skill.recurso("encabezado.md").format(
        fecha=historia._fecha((fecha or datetime.date.today()).isoformat()), consulta_id=state.get("consulta_id", "—"),
        nombre=p["nombre"], paciente_id=state["paciente_id"], sexo=historia.SEXO.get(p["sexo"], p["sexo"]),
        edad=p["edad"], generador=generador).strip()


def guardar(state, borrador, cuerpo):
    """Guarda la nota que aprobó el profesional (encabezado por código + cuerpo, editado o no). Devuelve su nota_id."""
    cuerpo = (cuerpo or "").strip()
    if not cuerpo:
        raise NotaError("La nota no puede estar vacía.")
    if "consulta_id" not in state:
        raise NotaError("La consulta no está guardada en la base.")
    generador = borrador["generador"] + (" · editada por el profesional" if cuerpo != borrador["original"].strip() else "")
    texto = f"{encabezado(state, generador)}\n\n{cuerpo}"
    try:
        return database.save_consultation_note(state["consulta_id"], datetime.datetime.now().isoformat(timespec="seconds"),
                                               texto, generador)
    except ValueError as exc:
        raise NotaError(str(exc)) from exc


def motivos_para_documentar(state, review=None):
    """Regla (no es una decisión del agente): motivos visibles para sugerir que se documente la consulta. El botón de
    la nota está siempre habilitado; esto solo lo resalta."""
    motivos = []
    if state.get("probabilidad", 0) >= THRESHOLD:
        motivos.append("estimación positiva del clasificador")
    if (review or {}).get("estado") == INCORRECTA:
        motivos.append("marcaste la predicción como incorrecta")
    a = state.get("rag", {}).get("agente") or {}
    if a.get("decidio"):
        agregadas = [p["nota_id"] for p in a.get("pertinentes", []) if p.get("origen") == "historia"]
        if agregadas:
            motivos.append(f"el agente agregó un antecedente que no encontró la búsqueda ({', '.join(agregadas)})")
        if a.get("descartadas"):
            motivos.append(f"el agente descartó evidencia ({', '.join(d['nota_id'] for d in a['descartadas'])})")
    return motivos
