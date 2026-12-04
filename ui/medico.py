"""Pantalla Médico.
Paso 1 · Revisión previa a la predicción: el profesional ve lo declarado y su validación, confirma o corrige los datos
(las correcciones quedan registradas) y recién ahí ejecuta el clasificador.
Paso 2 · Resultado, en tres vistas del mismo resumen: A · Resumen y evidencia, B · Nota clínica, C · Cómo se generó.
Al finalizar la revisión, el LLM redacta y persiste una nota en el historial del paciente."""
import re
import streamlit as st
from src import llm, nodes
from src.config import LABELS, MEASURED_OPTIONAL, OPTIONAL, REQUIRED, UNITS
from src.nodes import validar_campo
from ui import estado
from ui.comun import (cap, SECCIONES, chip, con_chips, confusion_html, descripcion_modelo, fmt, gauge, global_expl, h,
                      html_block, note_card, pill, secciones, verdict)
from ui.paciente import TRI, TRI_INV

NUM = ["edad", "temperatura", "spo2", "fr", "fc"]
SINT = ["tos_productiva", "disnea", "dolor_pleuritico", "epoc"]

def _sn(v): return "No sé" if v is None else ("sí" if v else "no")
def _numtxt(v): return "" if v is None else f"{v:g}".replace(".", ",")

def cabecera(fila):
    st.header(f"{fila['nombre']}  ·  {fila['paciente_id']}")
    st.caption(f"{int(fila['edad'])} años · {'femenino' if fila['sexo'] == 'F' else 'masculino'} · historia clínica simulada")

# ================================================================================================================
# Paso 1 · revisión previa
# ================================================================================================================
def _k(pid, f, campo): return f"mr_{pid}_{f['version']}_{campo}"

def _aplicar_sug(key, sug):
    st.session_state[key] = _numtxt(sug)

def render_revision(pid, f):
    d0, extra = f["datos"], f.get("extra", {})
    # Al volver desde el resultado, los campos arrancan con lo que se usó en la última predicción (incluye lo que corrigió
    # el profesional). Streamlit descarta el estado de un widget que no se dibujó, por eso no alcanza con su key.
    previo = estado.resultado(pid)
    d_ini = previo["datos"] if previo else d0
    st.subheader("Revisión previa a la predicción")
    st.caption("Confirmá o corregí lo que declaró el paciente antes de ejecutar el clasificador. "
               "Las correcciones quedan registradas y se informan en el resumen.")
    izq, der = st.columns([1, 1.3])
    with izq:
        with st.container(border=True):
            html_block('<span class="src s-pat">Paciente · lo declarado</span>')
            st.markdown(f"**Origen:** {'chat guiado' if f.get('origen') == 'chat' else 'formulario'} · enviado {f['ts'][11:16]}")
            st.markdown(f"**Motivo:** {h(extra.get('motivo') or '—')}")
            sint = [LABELS[s] for s in SINT if d0.get(s)] + (["fiebre"] if extra.get("fiebre") else [])
            st.markdown(f"**Refiere:** {', '.join(sint) or 'ninguno de los síntomas preguntados'}")
            st.markdown(f"**Medicación:** {h(extra.get('medicacion') or '—')} · **Alergias:** {h(extra.get('alergias') or 'No sé')}")
            for c in f.get("correcciones", []):
                html_block(f'<p class="note">{pill("corregido")} {h(LABELS[c["campo"]])}: escribió {h(c["original"])}, '
                           f'confirmó {h(c["valor"])}</p>')
    with der:
        with st.container(border=True):
            html_block('<span class="src s-pat">Datos que usa el clasificador</span>')
            datos, corr_prof, hay_error = {}, [], False
            cols = st.columns(3)
            for i, campo in enumerate(NUM):
                key = _k(pid, f, campo)
                st.session_state.setdefault(key, _numtxt(d_ini.get(campo)))
                with cols[i % 3]:
                    v = st.text_input(f"{cap(LABELS[campo].split(' (')[0])} ({UNITS[campo]})", key=key)
                    r = validar_campo(campo, v)
                    if r["estado"] == "error":
                        hay_error = True
                        st.markdown(f'<span style="color:var(--warn);font-size:13px">{h(r["msg"])}</span>', unsafe_allow_html=True)
                        if r["sug"] is not None:
                            st.button(f"¿{_numtxt(r['sug'])} {UNITS[campo]}?", key=key + "_sug", on_click=_aplicar_sug, args=(key, r["sug"]))
                    elif r["estado"] == "falta":
                        msg = "Obligatorio: sin este dato no se ejecuta el modelo." if campo in REQUIRED else "Sin dato: se imputa y se informa."
                        st.markdown(f'<span style="color:var(--{"warn" if campo in REQUIRED else "muted"});font-size:13px">{msg}</span>',
                                    unsafe_allow_html=True)
                datos[campo] = r["valor"]
                if r["estado"] != "error" and r["valor"] != d0.get(campo):
                    corr_prof.append({"campo": campo, "original": _numtxt(d0.get(campo)) or "sin dato", "valor": _numtxt(r["valor"]) or "sin dato",
                                      "por": "profesional"})
            ks = _k(pid, f, "sexo"); st.session_state.setdefault(ks, d_ini.get("sexo") or "F")
            with cols[2]: datos["sexo"] = st.selectbox("Sexo", ["F", "M"], key=ks)
            cols = st.columns(2)
            for i, campo in enumerate(SINT):
                key = _k(pid, f, campo); st.session_state.setdefault(key, TRI_INV[d_ini.get(campo)])
                with cols[i % 2]:
                    datos[campo] = TRI[st.radio(cap(LABELS[campo]), list(TRI), key=key, horizontal=True)]
                if datos[campo] != d0.get(campo):
                    corr_prof.append({"campo": campo, "original": _sn(d0.get(campo)), "valor": _sn(datos[campo]), "por": "profesional"})
    # Validación en seco: lo mismo que hará el nodo validar del flujo
    corr = [c for c in f.get("correcciones", []) if c["campo"] not in {x["campo"] for x in corr_prof}] + corr_prof
    if not hay_error:
        v = nodes.validar({"datos": datos, "extra": extra, "correcciones": corr})
        with st.container(border=True):
            st.markdown("**Estado de los datos**")
            if not v["validacion"]:
                html_block(f'<p class="note">{pill("ok")} Todos los datos completos y dentro de rango.</p>')
            for x in v["validacion"]:
                html_block(f'<p class="note" style="margin:2px 0">{pill(x["estado"])} {h(x["campo"])}: {h(x["nota"])}</p>')
            if v["ruta"] == "pedir_datos":
                st.warning(v["respuesta"].replace("No se ejecutó el modelo. ¿Podés completarlos o corregirlos?",
                                                  "El clasificador no se va a ejecutar hasta completarlos o corregirlos."))
    usar = st.checkbox(f"Redactar el resumen con LLM ({llm.modelo_nombre()})" if llm.disponible() else
                       "Redactar el resumen con LLM (requiere LLM_API_KEY en .env)",
                       value=llm.disponible(), disabled=not llm.disponible(), key=f"llm_{pid}",
                       help="El texto del LLM se verifica (probabilidad, clase, citas, faltantes); si no cumple o el servicio "
                            "falla se usa la plantilla determinística.")
    if st.button("Confirmar datos y ejecutar predicción", type="primary", disabled=hay_error, key=f"run_{pid}"):
        with st.spinner("Clasificador → historial → resumen → verificación…"):
            s = estado.ejecutar(pid, datos, extra, corr, usar)
        if s["ruta"] == "pedir_datos":
            st.warning(s["respuesta"])
        else:
            st.rerun()

# ================================================================================================================
# Paso 2 · piezas del resultado
# ================================================================================================================
def _texto_resumen(pid, s):
    rev = estado.revision(pid)
    return (rev or {}).get("resumen_editado") or s["respuesta"]

def _citadas(s, texto):
    ids = set(re.findall(r"\[(N\d+)\]", texto))
    return [n for n in s["notas"] if n["nota_id"] in ids]

def _fuentes_sec(n, s, texto_sec):
    if n == 1: return chip("P")
    if n == 2: return chip("M")
    if n == 3:
        ids = re.findall(r"\[(N\d+)\]", texto_sec)
        return " ".join(chip(i) for i in dict.fromkeys(ids)) if ids else chip("H")
    return ""

def panel_resumen(pid, s):
    texto = _texto_resumen(pid, s)
    gen = s.get("generador", "")
    etiqueta = "Editado por el profesional" if (estado.revision(pid) or {}).get("resumen_editado") else \
               ("Generado por LLM" if gen.startswith("llm") else "Generado con plantilla")
    with st.container(border=True):
        c = st.columns([3, 2])
        c[0].markdown("### Resumen para revisión")
        c[1].markdown(f'<div style="text-align:right;margin-top:14px"><span class="pill pend">{etiqueta} · no es un diagnóstico</span></div>',
                      unsafe_allow_html=True)
        sec = secciones(texto)
        for n, titulo in enumerate(SECCIONES, start=1):
            if n == 4:
                html_block('<span class="src s-warn">Falta confirmar</span>')
            else:
                html_block(f'<span class="src {["", "s-pat", "s-ml", "s-rag"][n]}">{h(titulo[3:])}</span> {_fuentes_sec(n, s, sec.get(n, ""))}')
            st.markdown(con_chips(sec.get(n, "—")), unsafe_allow_html=True)
        if not s.get("verificacion", {}).get("ok", True):
            st.warning("El resumen del LLM no pasó la verificación y se reemplazó por la plantilla (ver «Cómo se generó»).")
        revision_controles(pid, s)

def _finalizar(pid):
    """Callback (corre antes de dibujar la barra lateral, por eso puede cambiar paciente y pantalla)."""
    from ui.comun import pacientes
    try:
        estado.finalizar(pid)
    except llm.NoteGenerationError as exc:
        st.session_state["_error"] = str(exc)
        return
    ids = pacientes()["paciente_id"].tolist()
    sig = ids[(ids.index(pid) + 1) % len(ids)]
    fila = pacientes().set_index("paciente_id").loc[sig]
    st.session_state["paciente"] = f"{sig} · {fila['nombre']}"
    st.session_state["pantalla"] = "Paciente"; st.session_state["var_Paciente"] = "A"
    st.session_state["_aviso"] = f"Consulta de {pid} finalizada. Formulario listo para el siguiente paciente ({sig})."

def revision_controles(pid, s):
    rev = estado.revision(pid)
    if rev:
        c = st.columns([4, 1])
        c[0].success(f"{rev['estado']}" + (f" — «{rev['comentario']}»" if rev.get("comentario") else ""))
        if c[1].button("Deshacer", key=f"undo_{pid}"):
            estado.deshacer_revision(pid); st.rerun()
        if not llm.disponible():
            st.warning("Configura LLM_API_KEY para generar y guardar la nota clínica al finalizar.")
        st.button("Finalizar consulta y atender al siguiente paciente", type="primary", key=f"fin_{pid}",
                  on_click=_finalizar, args=(pid,),
                  disabled=not llm.disponible(),
                  help="Borra de la pantalla los datos de este paciente y deja el formulario listo para el siguiente. "
                       "La nota generada por el LLM y el registro en SQLite se conservan.")
        return
    modo = st.session_state.get(f"modo_{pid}")
    c = st.columns(3)
    if c[0].button("Marcar como revisado", type="primary", key=f"ok_{pid}"):
        estado.guardar_revision(pid, "Revisado por el profesional"); st.rerun()
    if c[1].button("Editar", key=f"edit_{pid}"):
        st.session_state[f"modo_{pid}"] = "editar"; st.rerun()
    if c[2].button("Predicción incorrecta", key=f"wrong_{pid}"):
        st.session_state[f"modo_{pid}"] = "incorrecta"; st.rerun()
    if modo == "editar":
        nuevo = st.text_area("Resumen (editable)", value=s["respuesta"], height=320, key=f"txt_{pid}")
        v = nodes.verificar({**s, "resumen": nuevo, "generador": "profesional"})["verificacion"]
        fallas = [k for k, ok in v.items() if k != "ok" and not ok]
        if fallas:
            st.info("Tu edición ya no cumple: " + ", ".join(VERIF.get(k, k) for k in fallas) + ". Podés guardarla igual.")
        if st.button("Guardar edición", key=f"saveedit_{pid}"):
            estado.guardar_revision(pid, "Resumen editado por el profesional", resumen_editado=nuevo)
            st.session_state.pop(f"modo_{pid}", None); st.rerun()
    elif modo == "incorrecta":
        com = st.text_input("¿Qué está mal? (opcional, queda registrado en SQLite)", key=f"com_{pid}")
        if st.button("Registrar", key=f"savewrong_{pid}"):
            estado.guardar_revision(pid, "Predicción marcada como incorrecta", comentario=com or None)
            st.session_state.pop(f"modo_{pid}", None); st.rerun()

VERIF = {"probabilidad_reproducida": "reproduce la probabilidad del modelo", "clase_reproducida": "reproduce la clase",
         "citas_solo_notas_recuperadas_del_paciente": "cita solo notas recuperadas de este paciente",
         "sin_citas_a_notas_descartadas": "no cita notas debajo del umbral",
         "sin_antecedentes_declarado": "declara «sin antecedentes» si no hubo notas",
         "faltantes_mencionados": "nombra cada dato faltante"}

def panel_paciente(s):
    d, e = s["datos"], s.get("extra", {})
    def num(k): return f"{d[k]:g}" if d.get(k) is not None else '<span style="color:var(--warn)">falta</span>'
    sint = [LABELS[x] for x in SINT[:3] if d.get(x)] + (["fiebre"] if e.get("fiebre") else [])
    with st.container(border=True):
        html_block(f'<span class="src s-pat">Paciente</span>'
                   f'<p><b>Motivo</b><br>{h(e.get("motivo") or "—")}</p>'
                   f'<p><b>Síntomas</b><br>{h(", ".join(sint) or "ninguno de los preguntados")}</p>'
                   f'<p><b>Signos</b><br>{num("temperatura")} °C · SpO₂ {num("spo2")} % · FR {num("fr")} · FC {num("fc")}</p>'
                   f'<p><b>Crónicas</b><br>EPOC: {_sn(d.get("epoc"))} · Medicación: {h(e.get("medicacion") or "—")}</p>')
        for x in s.get("validacion", []):
            html_block(f'<p class="note" style="margin:2px 0">{pill(x["estado"])} {h(x["campo"])}: {h(x["nota"])}</p>')

def panel_clasificador(s):
    p, ex = s["probabilidad"], s["explicacion"]
    with st.container(border=True):
        html_block(f'<span class="src s-ml">Clasificador</span><div class="prob"><b>{fmt(p)}</b>{verdict(p)}</div>{gauge(p)}')
        filas = "".join(f'<li style="display:flex;justify-content:space-between"><span>{h(t["variable"])}{" (imputado)" if t["faltante"] else ""}</span>'
                        f'<span style="font-family:monospace;color:var({"--up" if t["contribucion"] >= 0 else "--down"})">'
                        f'{"+" if t["contribucion"] >= 0 else "−"}{fmt(abs(t["contribucion"]))}</span></li>' for t in ex["todas"][:3])
        html_block(f'<ul style="list-style:none;padding:0;margin:8px 0">{filas}</ul>')
        with st.expander("Desempeño del clasificador"):
            html_block(confusion_html(global_expl().confusion("Todos"), p >= 0.5))
            st.caption(descripcion_modelo())

def panel_historial(pid, s):
    with st.container(border=True):
        html_block('<span class="src s-rag">Historial</span>')
        if s["notas"]:
            html_block("".join(note_card(n) for n in s["notas"]))
        else:
            html_block(f'<p class="note">Sin antecedentes relevantes en las {s["rag"]["indexadas"]} notas de este paciente.</p>')
        st.caption(f"Búsqueda limitada a {pid} ({s['rag']['indexadas']} notas indexadas).")

# ---------------------------------------------------------------------------------------------------------------
def vista_a(pid, s):
    panel_resumen(pid, s)
    c = st.columns(3)
    with c[0]: panel_paciente(s)
    with c[1]: panel_clasificador(s)
    with c[2]: panel_historial(pid, s)

def vista_b(pid, s):
    texto = _texto_resumen(pid, s); sec = secciones(texto)
    izq, der = st.columns([2.3, 1])
    with izq:
        with st.container(border=True):
            st.markdown('<span class="pill pend">Resumen para revisión · nota clínica</span>', unsafe_allow_html=True)
            for n, titulo in [(1, "Lo que refiere el paciente"), (2, "Clasificador"), (3, "Antecedentes")]:
                st.markdown(f"#### {titulo}")
                st.markdown(con_chips(sec.get(n, "—")), unsafe_allow_html=True)
            st.markdown('<h4 style="color:var(--warn)">Falta confirmar</h4>', unsafe_allow_html=True)
            st.markdown(con_chips(sec.get(4, "—")), unsafe_allow_html=True)
            revision_controles(pid, s)
    with der:
        st.markdown("**Notas citadas**")
        cit = _citadas(s, texto)
        if cit:
            html_block("".join(note_card(n) for n in cit))
        else:
            st.caption("Ninguna. No hubo antecedentes relevantes.")

def vista_c(pid, s):
    st.subheader("Cómo se generó el resumen")
    st.caption("Tres entradas, un generador con instrucciones fijas (LLM o plantilla) y una verificación automática.")
    izq, der = st.columns([1, 1.25])
    d, ex, rag = s["datos"], s["explicacion"], s["rag"]
    with izq:
        with st.container(border=True):
            html_block(f'<span class="src s-pat">Paciente</span><p class="note">{h(((s.get("extra") or {}).get("motivo") or "").rstrip(".") + ". " if (s.get("extra") or {}).get("motivo") else "")}'
                       f'{h(nodes._fmt_decl(d))}</p>')
        with st.container(border=True):
            html_block(f'<span class="src s-ml">Clasificador</span><p class="note"><b>{fmt(s["probabilidad"])}</b> · principales: '
                       f'{h(", ".join(t["variable"] for t in ex["todas"][:3]))} · {h(ex["metodo"])}</p>')
        with st.container(border=True):
            html_block(f'<span class="src s-rag">Historial</span><p class="note">Índice {"de embeddings" if rag.get("backend") == "st" else "TF-IDF"} '
                       f'armado solo con las {rag["indexadas"]} notas de {pid}, traídas por SQL (<code>{h(rag["filtro"])}</code>), '
                       f'top {rag["k"]}, umbral {fmt(rag["umbral"])}.<br>'
                       f'Consulta: «{h(rag["consulta"])}»</p>')
            rec = ", ".join(f'{n["nota_id"]} ({fmt(n["score"])})' for n in s["notas"]) or "ninguna"
            st.caption(f"Recuperadas: {rec}")
            with st.expander("Notas debajo del umbral (no se pasan al resumen)"):
                if not s.get("notas_descartadas"): st.caption("Ninguna.")
                for n in s.get("notas_descartadas", []):
                    st.markdown(f"`{n['nota_id']}` · {n['tipo']} · {n['fecha']} — score {fmt(n['score'])}")
    with der:
        with st.container(border=True):
            st.markdown("**Instrucciones del generador**")
            st.markdown("1. Separar lo que dice el paciente, el clasificador y el historial (4 secciones fijas).\n"
                        "2. Reproducir exactamente la probabilidad y la clase del modelo.\n"
                        "3. Citar cada nota por su identificador; no citar notas no recuperadas.\n"
                        "4. Si no hay notas: «No se encontraron antecedentes relevantes».\n"
                        "5. Marcar como «(inferencia)» lo que combine fuentes. Listar lo que falta. No diagnosticar.")
            st.caption(f"Generador usado: {s.get('generador')}")
        panel_resumen(pid, s)
        with st.container(border=True):
            st.markdown("**Verificación automática** (nodo `verificar`)")
            v = s.get("verificacion", {})
            for k, label in VERIF.items():
                html_block(f'<div style="display:flex;justify-content:space-between;margin:3px 0"><span>{cap(h(label))}</span>'
                           f'{pill("ok") if v.get(k) else pill("error")}</div>')
            if v.get("corregido_con_plantilla"):
                st.warning("El texto del LLM falló algún control y se reemplazó por la plantilla verificable.")

VISTAS = {"A": vista_a, "B": vista_b, "C": vista_c}

def render(pid, fila, variante):
    cabecera(fila)
    f, s = estado.ficha(pid), estado.resultado(pid)
    if not f:
        st.info("Este paciente todavía no envió la preconsulta. Completala en la pantalla **Paciente**, "
                "o usá **Cargar ejemplo preparado** en la barra lateral.")
        return
    etapa = st.session_state.etapa.get(pid, "revision")
    if etapa == "revision" or not s:
        render_revision(pid, f)
        return
    c = st.columns([5, 1.4])
    c[0].caption(f"Ficha {'del chat' if f.get('origen') == 'chat' else 'del formulario'} · predicción ejecutada tras la revisión del profesional")
    if c[1].button("← Volver a revisar datos", key=f"back_{pid}",
                   help="Corregí o completá datos y volvé a ejecutar la predicción; el resultado anterior se reemplaza."):
        st.session_state.etapa[pid] = "revision"; st.rerun()
    VISTAS[variante](pid, s)
