"""Pantalla Médico.
Paso 1 · Revisión previa a la predicción: el profesional ve lo declarado y su validación, confirma o corrige los datos
(las correcciones quedan registradas) y recién ahí ejecuta el clasificador.
Paso 2 · Resultado, en tres vistas del mismo resumen: A · Resumen y evidencia, B · Nota clínica, C · Cómo se generó.
El profesional puede marcar la predicción como incorrecta (panel Clasificador), generar una nota nueva (borrador del LLM
que revisa, edita y guarda en el historial) y finalizar la consulta, que no genera ni guarda nota."""
import re
import streamlit as st
from src import llm, nodes, nota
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
    usar = st.checkbox(f"Usar LLM ({llm.modelo_nombre()}): revisión de evidencia con agente y redacción del resumen"
                       if llm.disponible() else "Usar LLM: revisión de evidencia y resumen (requiere LLM_API_KEY en .env)",
                       value=llm.disponible(), disabled=not llm.disponible(), key=f"llm_{pid}",
                       help="El agente decide qué notas del historial son evidencia de neumonía (puede descartar notas y "
                            "consultar la historia completa). El texto del LLM se verifica (probabilidad, clase, citas, "
                            "faltantes); si no cumple o el servicio falla se usa la plantilla determinística.")
    if st.button("Confirmar datos y ejecutar predicción", type="primary", disabled=hay_error, key=f"run_{pid}"):
        with st.spinner("Clasificador → historial → revisión de evidencia → resumen → verificación…"):
            s = estado.ejecutar(pid, datos, extra, corr, usar)
        if s["ruta"] == "pedir_datos":
            st.warning(s["respuesta"])
        else:
            st.rerun()

# ================================================================================================================
# Paso 2 · piezas del resultado
# ================================================================================================================
def _texto_resumen(pid, s):
    return s["respuesta"]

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

def panel_resumen(pid, s, acciones=False):
    texto = _texto_resumen(pid, s)
    etiqueta = "Generado por LLM" if s.get("generador", "").startswith("llm") else "Generado con plantilla"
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
        if acciones:
            acciones_consulta(pid, s)

def _finalizar(pid):
    """Callback (corre antes de dibujar la barra lateral, por eso puede cambiar paciente y pantalla). Cierra la consulta
    sin generar nota; si el profesional guardó una, ya está en el historial."""
    from ui.comun import pacientes
    guardada = estado.cerrar_consulta(pid)
    ids = pacientes()["paciente_id"].tolist()
    sig = ids[(ids.index(pid) + 1) % len(ids)]
    fila = pacientes().set_index("paciente_id").loc[sig]
    st.session_state["paciente"] = f"{sig} · {fila['nombre']}"
    st.session_state["pantalla"] = "Paciente"; st.session_state["var_Paciente"] = "A"
    st.session_state["_aviso"] = (f"Consulta de {pid} finalizada " + (f"con la nota {guardada}" if guardada else "sin nota")
                                  + f". Formulario listo para el siguiente paciente ({sig}).")

def control_prediccion_incorrecta(pid):
    """En el panel Clasificador: el profesional marca la predicción como incorrecta (queda en SQLite y entra a la nota)."""
    rev = estado.revision(pid)
    if rev:
        c = st.columns([4, 1.3])
        c[0].warning(f"{rev['estado']}" + (f" — «{rev['comentario']}»" if rev.get("comentario") else ""))
        if c[1].button("Deshacer", key=f"undo_{pid}"):
            estado.deshacer_revision(pid); st.rerun()
        return
    if st.session_state.get(f"modo_{pid}") != "incorrecta":
        if st.button("Predicción incorrecta", key=f"wrong_{pid}"):
            st.session_state[f"modo_{pid}"] = "incorrecta"; st.rerun()
        return
    com = st.text_input("¿Qué está mal? (opcional, queda registrado en SQLite y en la nota)", key=f"com_{pid}")
    c = st.columns(2)
    if c[0].button("Registrar", key=f"savewrong_{pid}"):
        estado.guardar_revision(pid, nota.INCORRECTA, comentario=com or None)
        st.session_state.pop(f"modo_{pid}", None); st.rerun()
    if c[1].button("Cancelar", key=f"cancelwrong_{pid}"):
        st.session_state.pop(f"modo_{pid}", None); st.rerun()

def acciones_consulta(pid, s):
    """Pie del resumen: «Generar nota nueva» (siempre habilitado con LLM; resaltado si hay motivos para documentar) y
    «Finalizar consulta y atender al siguiente» (no genera ni guarda nota)."""
    st.divider()
    guardada, bor = estado.nota_guardada(pid), estado.borrador(pid)
    motivos = nota.motivos_para_documentar(s, estado.revision(pid))
    if motivos and not guardada:
        st.info("Se sugiere documentar: " + "; ".join(motivos) + ".")
    c = st.columns(2)
    if guardada:
        c[0].button(f"Nota guardada ({guardada})", key=f"nota_{pid}_hecha", disabled=True)
    elif c[0].button("Generar nota nueva", key=f"nota_{pid}_generar", type="primary" if motivos else "secondary",
                     disabled=not llm.disponible() or bool(bor),
                     help="El LLM redacta un borrador con la skill nota-clinica-consulta; lo revisás, lo editás y "
                          "decidís si se guarda en el historial."):
        with st.spinner("Redactando el borrador de la nota…"):
            try:
                estado.generar_borrador(pid)
            except nota.NotaError as exc:
                st.session_state["_error"] = str(exc)
        st.rerun()
    c[1].button("Finalizar consulta y atender al siguiente", key=f"fin_{pid}", on_click=_finalizar, args=(pid,),
                help="Cierra la consulta y deja el formulario listo para el siguiente paciente. No genera ni guarda nota.")
    if not llm.disponible() and not guardada:
        st.caption("Configurá LLM_API_KEY para generar la nota.")
    if bor:
        st.caption("Hay un borrador sin guardar: si finalizás la consulta, se descarta.")
        borrador_nota(pid, s, bor)

NOTA_VERIF = {"secciones_en_orden": "tiene las cinco secciones en orden",
              "sin_texto_fuera_de_secciones": "no tiene texto fuera de las secciones",
              "sin_datos_del_encabezado": "no repite título ni datos del paciente",
              "largo_de_secciones": "respeta el largo de cada sección",
              "revision_del_profesional": "registra la revisión del profesional"}

def borrador_nota(pid, s, bor):
    """Borrador editable: encabezado fijo (lo arma el código) + cuerpo que el profesional puede corregir."""
    with st.container(border=True):
        st.markdown(nota.encabezado(s, bor["generador"]))
        cuerpo = st.text_area("Cuerpo de la nota (editable)", value=bor["cuerpo"], height=360, key=f"nota_{pid}_cuerpo")
        v = nota.verificar(cuerpo, s, estado.revision(pid))
        fallas = [k for k, ok in v.items() if k != "ok" and not ok]
        if fallas:
            st.warning("La nota no cumple: " + ", ".join({**VERIF, **NOTA_VERIF}.get(k, k) for k in fallas)
                       + ". Podés corregirla o guardarla igual.")
        else:
            st.caption("Verificación automática: OK.")
        c = st.columns(2)
        if c[0].button("Guardar en el historial", type="primary", key=f"nota_{pid}_guardar"):
            try:
                estado.guardar_nota(pid, cuerpo)
            except nota.NotaError as exc:
                st.session_state["_error"] = str(exc)
            st.rerun()
        if c[1].button("Descartar borrador", key=f"nota_{pid}_descartar"):
            estado.descartar_borrador(pid)
            st.session_state.pop(f"nota_{pid}_cuerpo", None); st.rerun()

VERIF = {"probabilidad_reproducida": "reproduce la probabilidad del modelo", "clase_reproducida": "reproduce la clase",
         "citas_solo_notas_recuperadas_del_paciente": "cita solo notas recuperadas de este paciente",
         "sin_citas_a_notas_descartadas": "no cita notas descartadas (umbral o agente)",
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

def panel_clasificador(pid, s):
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
        control_prediccion_incorrecta(pid)

def decisiones_agente(s):
    """Lo que decidió el agente de revisión de evidencia, en líneas cortas para el médico."""
    a = s.get("rag", {}).get("agente")
    if not a:
        return []
    if not a.get("decidio"):
        return [f"El agente no llegó a decidir ({a.get('error', '')[:80]}); se usó la búsqueda léxica."]
    L = [f"Agregó {p['nota_id']} desde la historia completa: {p['motivo']}" for p in a["pertinentes"] if p["origen"] == "historia"]
    L += [f"Descartó {d['nota_id']}: {d['motivo']}" for d in a["descartadas"]]
    return L or ["Revisó la evidencia y la mantuvo sin cambios."]

def panel_historial(pid, s):
    with st.container(border=True):
        html_block('<span class="src s-rag">Historial</span>')
        if s["notas"]:
            html_block("".join(note_card(n) for n in s["notas"]))
        else:
            html_block(f'<p class="note">Sin antecedentes relevantes en las {s["rag"]["indexadas"]} notas de este paciente.</p>')
        for linea in decisiones_agente(s):
            html_block(f'<p class="note" style="margin:2px 0">{pill("agente")} {h(linea)}</p>')
        st.caption(f"Búsqueda limitada a {pid} ({s['rag']['indexadas']} notas indexadas)."
                   + (" Evidencia revisada por el agente." if s.get("rag", {}).get("agente", {}).get("decidio") else ""))

# ---------------------------------------------------------------------------------------------------------------
def vista_a(pid, s):
    panel_resumen(pid, s, acciones=True)
    c = st.columns(3)
    with c[0]: panel_paciente(s)
    with c[1]: panel_clasificador(pid, s)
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
                if n == 2:
                    control_prediccion_incorrecta(pid)
            st.markdown('<h4 style="color:var(--warn)">Falta confirmar</h4>', unsafe_allow_html=True)
            st.markdown(con_chips(sec.get(4, "—")), unsafe_allow_html=True)
            acciones_consulta(pid, s)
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
            st.caption(f"Evidencia que recibe el resumen: {rec}")
            with st.expander("Notas que no se pasan al resumen (debajo del umbral o descartadas por el agente)"):
                if not s.get("notas_descartadas"): st.caption("Ninguna.")
                for n in s.get("notas_descartadas", []):
                    st.markdown(f"`{n['nota_id']}` · {n['tipo']} · {n['fecha']} — score {fmt(n['score'])}")
        agente_c(s)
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

def agente_c(s):
    """Vista C: la traza del agente (qué tools llamó y quién decidió cada paso) y sus decisiones."""
    a = s.get("rag", {}).get("agente")
    with st.container(border=True):
        html_block('<span class="src s-rag">Agente · revisión de evidencia</span>')
        if not a:
            st.caption("No corrió: sin LLM, el resumen usa lo que trajo la búsqueda léxica.")
            return
        if a.get("decidio"):
            st.caption(f"Skill {a['skill']} · {a['modelo']} · {a['pasos']} paso(s) del LLM")
        for t in a.get("traza", []):
            html_block(f'<p class="note" style="margin:2px 0">{t["paso"]}. <code>{h(t["tool"] or "sin tool")}</code> '
                       f'· decide: {h(t["decide"])}</p>')
        for linea in decisiones_agente(s):
            html_block(f'<p class="note" style="margin:2px 0">{pill("agente")} {h(linea)}</p>')
        if a.get("decidio"):
            for p in a["pertinentes"]:
                if p["origen"] == "búsqueda":
                    html_block(f'<p class="note" style="margin:2px 0">{pill("ok")} Mantuvo {h(p["nota_id"])}: {h(p["motivo"])}</p>')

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
