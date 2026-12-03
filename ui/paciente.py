"""Pantalla Paciente: A · Formulario y B · Chat. Valida cada dato al ingresarlo, sugiere correcciones probables y
envía la ficha al equipo médico. Esta pantalla NO muestra resultados: son para el profesional."""
import streamlit as st
from src import casos, entrevista
from src.config import LABELS, RANGES, UNITS
from src.nodes import parse_num, validar_campo
from ui import estado
from ui.comun import h, html_block, pill

TRI = {"Sí": True, "No": False, "No sé": None}
TRI_INV = {True: "Sí", False: "No", None: "No sé"}
MOTIVO_MAX_CHARS = 500
MEDICIONES = [("temperatura", "Temperatura", "Última medición"), ("spo2", "Saturación (SpO₂)", "Oxímetro de dedo, en reposo"),
              ("fr", "Respiraciones por minuto", "Contá 30 s y multiplicá por 2"), ("fc", "Pulso", "Contá 30 s y multiplicá por 2")]
SINTOMAS = [("tos_productiva", "Tos con flema"), ("disnea", "Falta de aire"), ("dolor_pleuritico", "Dolor en el pecho al respirar")]

def k(pid, campo): return f"pf_{pid}_{campo}"

def _init_form(pid, fila):
    if st.session_state.get(k(pid, "_init")):
        return
    st.session_state[k(pid, "edad")] = str(int(fila["edad"]))
    st.session_state[k(pid, "sexo")] = fila["sexo"]
    for c, *_ in MEDICIONES: st.session_state[k(pid, c)] = ""
    for c, _ in SINTOMAS + [("epoc", "")]: st.session_state[k(pid, c)] = "No"
    for c in ("motivo", "medicacion", "alergias"): st.session_state[k(pid, c)] = ""
    st.session_state[k(pid, "fiebre")] = False
    st.session_state[k(pid, "_corr")] = {}
    st.session_state[k(pid, "_init")] = True

def cargar_ejemplo(pid):
    """Rellena el formulario (y reinicia el chat) con la ficha preparada del paciente."""
    ej = casos.ejemplo(pid)
    if not ej:
        return
    for c, v in ej["num"].items(): st.session_state[k(pid, c)] = v
    st.session_state[k(pid, "sexo")] = ej["sexo"]
    for c, v in ej["sint"].items(): st.session_state[k(pid, c)] = TRI_INV[v]
    e = ej["extra"]
    st.session_state[k(pid, "motivo")] = e.get("motivo", ""); st.session_state[k(pid, "medicacion")] = e.get("medicacion", "")
    st.session_state[k(pid, "alergias")] = e.get("alergias", ""); st.session_state[k(pid, "fiebre")] = bool(e.get("fiebre"))
    st.session_state[k(pid, "_corr")] = {}
    st.session_state[k(pid, "_init")] = True

def _aplicar_sug(pid, campo, original, sug):
    st.session_state[k(pid, campo)] = f"{sug:g}".replace(".", ",")
    st.session_state[k(pid, "_corr")][campo] = {"campo": campo, "original": original, "valor": f"{sug:g}".replace(".", ","),
                                                 "por": "paciente"}

def _num_field(pid, campo, label, hint):
    v = st.text_input(f"{label} ({UNITS[campo]})", key=k(pid, campo), placeholder="vacío = no lo pude medir")
    r = validar_campo(campo, v)
    if r["estado"] == "error":
        st.markdown(f'<span style="color:var(--warn);font-size:13px">{h(r["msg"])}</span>', unsafe_allow_html=True)
        if r["sug"] is not None:
            st.button(f"¿Quisiste decir {r['sug']:g} {UNITS[campo]}?".replace(".", ","), key=k(pid, f"sug_{campo}"),
                      on_click=_aplicar_sug, args=(pid, campo, v, r["sug"]))
    elif r["estado"] == "falta":
        st.caption(r["msg"])
    else:
        st.caption(hint)
    return r

def ficha_desde_form(pid):
    """Lee el formulario -> (ficha, errores). La ficha usa el mismo formato que la entrevista por chat."""
    ss, errores = st.session_state, []
    datos = {"sexo": ss[k(pid, "sexo")]}
    for c in ["edad"] + [m[0] for m in MEDICIONES]:
        r = validar_campo(c, ss[k(pid, c)])
        if r["estado"] == "error": errores.append(f"{LABELS[c]}: {r['msg']}")
        datos[c] = r["valor"]
    for c, _ in SINTOMAS + [("epoc", "")]:
        datos[c] = TRI[ss[k(pid, c)]]
    extra = {"motivo": ss[k(pid, "motivo")].strip(), "fiebre": ss[k(pid, "fiebre")],
             "medicacion": ss[k(pid, "medicacion")].strip(), "alergias": ss[k(pid, "alergias")].strip()}
    # una corrección vale solo si el valor actual sigue siendo el corregido
    corr = [c for c in ss[k(pid, "_corr")].values() if datos.get(c["campo"]) == parse_num(c["valor"])]
    return {"datos": datos, "extra": extra, "correcciones": corr, "origen": "formulario"}, errores

def render_formulario(pid, fila):
    _init_form(pid, fila)
    st.header("Hola!! Antes de tu consulta")
    st.write("Completá lo que puedas. Si no tenés un dato, dejalo vacío.")
    izq, der = st.columns([2.2, 1])
    with izq:
        with st.container(border=True):
            st.subheader("Como te sentís?")
            motivo = st.text_area("Contanos con tus palabras", key=k(pid, "motivo"), height=70,
                                  max_chars=MOTIVO_MAX_CHARS)
            st.caption(f"{len(motivo)}/{MOTIVO_MAX_CHARS} caracteres")
            c = st.columns(2)
            c[0].checkbox("Fiebre", key=k(pid, "fiebre"))
            for i, (campo, label) in enumerate(SINTOMAS):
                with c[(i + 1) % 2]:
                    st.radio(label, list(TRI), key=k(pid, campo), horizontal=True)
        with st.container(border=True):
            st.subheader("Mediciones en casa")
            c = st.columns(2); res = {}
            for i, (campo, label, hint) in enumerate(MEDICIONES):
                with c[i % 2]:
                    res[campo] = _num_field(pid, campo, label, hint)
        with st.container(border=True):
            st.subheader("Tu salud en general")
            c = st.columns(3)
            with c[0]:
                res["edad"] = _num_field(pid, "edad", "Edad del paciente",
                                         "Precargada de la ficha; corregila si está desactualizada.")
            c[1].selectbox("Sexo", ["F", "M"], key=k(pid, "sexo"))
            with c[2]: st.radio("EPOC o enfisema", list(TRI), key=k(pid, "epoc"), horizontal=True)
            c = st.columns(2)
            c[0].text_input("Medicación habitual", key=k(pid, "medicacion"),
                            placeholder="Opcional; escribí «Ninguna» si no tomás")
            c[1].text_input("Alergias a medicamentos", key=k(pid, "alergias"), placeholder="vacío = no sé")
        enviado = estado.ficha(pid) is not None
        if st.button("Reenviar al equipo médico" if enviado else "Enviar al equipo médico", type="primary", key=k(pid, "send")):
            f, errores = ficha_desde_form(pid)
            if errores:
                st.error("Corregí los campos marcados en rojo o dejalos vacíos: " + "; ".join(errores))
            else:
                estado.enviar_ficha(pid, f); st.rerun()
        if enviado:
            st.success("Enviado al equipo médico. Te van a llamar por tu nombre.")
    with der:
        with st.container(border=True):
            ok = sum(r["estado"] == "ok" for r in res.values())
            st.markdown("**Datos completos**")
            st.progress(ok / len(res))
            st.caption(f"{ok} de {len(res)} mediciones listas. Lo que falte le llega al médico como «falta confirmar».")
            st.caption("Esta pantalla no muestra resultados: son para el profesional.")

# ---------------------------------------------------------------------------------------------------------------
def _chat(pid, fila):
    ch = st.session_state.chats
    if pid not in ch:
        ch[pid] = entrevista.nuevo(fila)
    return ch[pid]

def _responder(pid, texto):
    entrevista.responder(st.session_state.chats[pid], texto)

def _reiniciar_chat(pid):
    st.session_state.chats.pop(pid, None)

def render_chat(pid, fila):
    e = _chat(pid, fila)
    st.header("Hola!! Antes de tu consulta")
    st.write("El asistente pregunta de a una cosa, valida cada respuesta y repregunta si algo no cierra.")
    izq, der = st.columns([2.2, 1])
    with izq:
        with st.container(border=True, height=430):
            for quien, t in e["msgs"]:
                html_block(f'<div class="chat-{quien}">{h(t)}</div>')
        ops = entrevista.opciones(e)
        if ops:
            cols = st.columns(len(ops) + 2)
            for i, o in enumerate(ops):
                cols[i].button(o, key=f"qr_{pid}_{len(e['msgs'])}_{i}", on_click=_responder, args=(pid, o))
        if not e["fin"]:
            txt = st.chat_input("Escribí tu respuesta…", key=f"chatin_{pid}")
            if txt:
                _responder(pid, txt); st.rerun()
    with der:
        with st.container(border=True):
            st.markdown("**Ficha para el médico**")
            filas = entrevista.estado_campos(e)
            if not filas: st.caption("Se completa a medida que respondés.")
            for nombre, valor, est in filas:
                html_block(f'<div style="display:flex;justify-content:space-between;gap:8px;margin:4px 0"><span>{h(nombre)}<br>'
                           f'<span class="note">{h(valor)}</span></span>{pill(est)}</div>')
            if e["fin"]:
                enviado = estado.ficha(pid) is not None and estado.ficha(pid).get("origen") == "chat"
                if st.button("Reenviar al equipo médico" if enviado else "Enviar al equipo médico", type="primary", key=f"chatsend_{pid}"):
                    estado.enviar_ficha(pid, entrevista.ficha(e)); st.rerun()
                if enviado: st.success("Enviado al equipo médico.")
            st.button("Reiniciar entrevista", key=f"chatreset_{pid}", on_click=_reiniciar_chat, args=(pid,))
