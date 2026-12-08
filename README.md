# TP Módulo 6 · Asistente de preconsulta de neumonía (Tema 1)

Prueba de concepto **académica**: valida los datos de un formulario, ejecuta un clasificador de ML, recupera notas del
historial del paciente (RAG) y genera un resumen **para revisión del profesional**. Todos los datos son **sintéticos**
(historias clínicas simuladas). No es una herramienta diagnóstica.

## Flujo
```mermaid
flowchart LR
  P[Paciente: formulario o chat guiado] -- valida cada dato, sugiere correcciones --> F[Ficha enviada]
  F --> R[Médico: revisión previa, confirma o corrige]
  R --> B[validar]
  B -- falta un obligatorio o fuera de rango --> X[pedir_datos: no se ejecuta el modelo]
  B -- ok --> C[predecir: RandomForest + SHAP]
  C --> D[recuperar: RAG restringido al paciente]
  D -- con LLM --> A[revisar_evidencia: agente con tools y skill]
  A --> E
  D -- sin LLM --> E[resumir: plantilla o LLM]
  E --> V[verificar: probabilidad, clase, citas, faltantes]
  V --> G[Resumen para revisión + Predicción incorrecta en el panel Clasificador]
  G --> H[Generar nota nueva: borrador del LLM que el médico edita y guarda en el historial]
  G --> I[Finalizar consulta y atender al siguiente: no genera ni guarda nota]
```
El modelo **no** se ejecuta cuando el paciente envía: primero el profesional revisa lo declarado (pantalla Médico).

### Dónde decide el agente
El flujo es fijo salvo en un nodo: `revisar_evidencia` (`src/agente.py`). Ahí el LLM revisa lo que trajo la búsqueda
léxica de antecedentes y decide, siguiendo la skill `skills/revisar-evidencia-neumonia/`:
- **aceptar** las notas que son evidencia de neumonía;
- **descartar** las que solo comparten palabras (por ejemplo, "se descarta neumonía"), con un motivo;
- **consultar la historia completa** (tool `obtener_historia_clinica`) para encontrar antecedentes escritos con otros
  términos ("NAC", "pulmonía"), y agregarlos.

Termina con la tool `registrar_decision`. Las tools de lectura están fijadas al paciente; el código rechaza cualquier
nota que el agente no haya visto, y si el LLM falla o no termina en 4 pasos, el resumen usa la búsqueda léxica. Sin
`LLM_API_KEY` el nodo no corre.

## Interfaz
La app de Streamlit tiene cuatro pantallas, todas sobre el flujo real (modelo, RAG y verificación); en la barra
lateral se elige paciente, pantalla y variante.

| Pantalla | Variante | Qué hace |
|---|---|---|
| **Paciente** | A · Formulario | Valida cada campo al escribirlo (rango plausible), ofrece «¿Quisiste decir 37,9 °C?», campo vacío = no lo pudo medir. No muestra resultados. |
| | B · Chat | Entrevista guiada: pregunta de a un dato, valida, repregunta y arma la «Ficha para el médico» (`src/entrevista.py`, determinística). |
| **Médico** | (paso previo) | **Revisión previa a la predicción**: lo declarado, el estado de cada dato (válido / corregido / falta) y los datos del modelo editables. Recién al confirmar se ejecuta el flujo. |
| | A · Resumen y evidencia | Resumen en 4 bloques con chips de fuente + paneles Paciente / Clasificador / Historial. «Predicción incorrecta» en el panel Clasificador (con comentario opcional; se guarda en SQLite). Al pie del resumen: «Generar nota nueva» (el LLM redacta un borrador con la skill `nota-clinica-consulta`, el médico lo edita y lo guarda en el historial; una nota por consulta) y «Finalizar consulta y atender al siguiente» (no genera ni guarda nota). Si hay motivos para documentar (estimación positiva, predicción marcada como incorrecta, evidencia que agregó o descartó el agente), se muestran y el botón de la nota se resalta. «← Volver a revisar datos» permite corregir y re-predecir. |
| | B · Nota clínica | El mismo resumen como nota, con las notas citadas al margen y los mismos botones. |
| | C · Cómo se generó | Entradas, consulta y umbral del RAG, notas descartadas, la traza del agente (tools que llamó y decisiones con motivo), instrucciones del generador y la verificación real. |
| **Explicabilidad** | A · Por variable | SHAP en escala de probabilidad; muestra que base + aportes = predicción. |
| | B · Reglas | Regla del paciente y árbol sustituto que imita al RandomForest (fidelidad en test). |
| | C · ¿Qué cambiaría? | Mueve valores y recalcula con el modelo real. |
| | D · Errores y fairness | Matriz de confusión por subgrupo (sexo, franja etaria) calculada sobre el test. |
| **Historial** | (sin variante) | Muestra todas las notas clínicas del paciente seleccionado, incluidas las notas LLM de consultas finalizadas, y marca cuáles recuperó el RAG para la consulta actual y cuáles agregó o descartó el agente. «Generar resumen de la historia (LLM)» redacta un resumen con la skill `skills/resumen-historia-clinica/` (solo se muestra, no se guarda; requiere `LLM_API_KEY`). |

Enlaces directos: `http://localhost:8501/?screen=medico&v=A&caso=P001&demo=1`
(`screen` = paciente | medico | explica | historial; `v` = A–D cuando corresponde; `caso` = P001–P007; `demo=1` carga la ficha de ejemplo y ejecuta).

## Frameworks y qué función cumple cada uno
| Herramienta | Función |
|---|---|
| **scikit-learn** | Pipeline de ML (imputación + RandomForest), búsqueda de hiperparámetros, métricas, y TF-IDF del retriever |
| **SQLite (`sqlite3`)** | Base relacional local para pacientes, notas clínicas, consultas y revisiones; usa el módulo incluido con Python, sin servidor adicional |
| **LangGraph** | Orquesta el flujo como grafo con estado y ruteo condicional (`src/graph.py`): pedir datos o predecir, y con o sin el nodo del agente |
| **LangChain** (`langchain-openai`) | Llamada al LLM (OpenAI o Groq) para redactar el resumen y el borrador de la nota; tools (`StructuredTool`) y `bind_tools` para el agente de revisión de evidencia |
| **SHAP** | Explica cada predicción individual (qué variables empujaron la probabilidad) |
| **fairlearn** | Verificación cruzada de la brecha entre subgrupos (equalized odds) |
| **Streamlit** | Interfaz de prueba para la cátedra |
| DeepAgents | **No se usa**: el camino es conocido y el agente tiene una sola decisión acotada (qué evidencia usar), que se resuelve con un bucle propio sobre `bind_tools`, más fácil de controlar y testear |

Sin `langgraph` el mismo flujo corre con `src/pipeline.py` (mismos nodos). Sin `shap` hay un respaldo de Shapley exacto;
sin API key el resumen se genera con una plantilla determinística.

## Puesta en marcha (desde una copia limpia)
```bash
git clone <URL_DEL_REPO> && cd tp-neumonia
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
python setup_all.py                                    # genera datos, entrena el modelo, calcula fairness
streamlit run app.py                                   # http://localhost:8501
```
El resumen previo puede usar una plantilla determinística si no hay LLM. El agente de revisión de evidencia, la nota
nueva y el resumen de la historia requieren `LLM_API_KEY` (para Groq, también `LLM_BASE_URL=https://api.groq.com/openai/v1`
y `LLM_MODEL`); finalizar la consulta no la requiere. Configura las variables en el entorno o en un `.env` local. No se distribuye un `.env.example`; `.env` está ignorado por Git y no debe subirse al
repositorio.
Alternativa sin interfaz: `python demo.py` (corre los 9 casos preparados; `--llm` usa el LLM si hay clave).

## Cómo probar un caso exitoso y uno problemático (en la interfaz)
En la barra lateral elegí el paciente y tocá **Cargar ejemplo preparado** (o completá el formulario a mano).

| | Paciente | Qué pasa | Resultado esperado |
|---|---|---|---|
| Exitoso | `P001` | Va directo a la revisión del médico → **Confirmar datos y ejecutar predicción** | Probabilidad alta, clase positivo, cita la nota N002; falta «alergias a medicamentos» |
| Corrección de un dato | `P003` | El formulario marca 3,79 °C fuera de rango → **¿Quisiste decir 37,9 °C?** → Enviar → revisión → ejecutar | Pulso sin medir: el modelo corre igual y lo informa como faltante; «No se encontraron antecedentes relevantes» |
| Problemático | `P002` | Falta la SpO₂ | La revisión avisa que es obligatoria y el clasificador **no** se ejecuta |
| Decisión del agente (requiere `LLM_API_KEY`) | `P007` | Va directo a la revisión → ejecutar con LLM | El agente consulta la historia, descarta N023 («se descarta neumonía») y agrega N020 («NAC»): el resumen cita N020 y N022. Se ve en Médico A y C, y en Historial |
| Chat | cualquiera | Paciente → B · Chat; probá «3.76» o «no lo puedo medir» | Repregunta / marca faltante y arma la ficha |

## Repetir la validación
```bash
python -m eval.run_eval            # 9 casos + retrieval + métricas del modelo -> reports/resultados_eval.md
python -m eval.run_eval --llm      # con LLM: resumen del LLM, agente en los casos (tools esperadas) y retrieval con/sin agente
python -m eval.run_eval --judge    # además, LLM-as-a-judge con la rúbrica de eval/judge_prompt.md
python -m tests.test_verificador   # el verificador detecta resúmenes defectuosos y citas a notas descartadas
python -m tests.test_entrevista    # el chat valida, sugiere correcciones y repregunta
python -m tests.test_app           # recorre la interfaz sin navegador (streamlit AppTest)
python -m tests.test_database      # comprueba la base SQLite y el guardado de consultas
python -m tests.test_llm           # nota de preconsulta: skill, verificación, edición, una por consulta (LLM simulado)
python -m tests.test_rag           # la tool de recuperación filtra por SQL, indexa solo al paciente y ve notas nuevas
python -m tests.test_historia      # tool de historia completa, skill y verificador del resumen (LLM simulado)
python -m tests.test_agente        # agente de revisión de evidencia: decisiones, controles y alternativa (LLM simulado)
python -m tests.test_evaluacion    # métricas de recuperación, perturbaciones, planilla y calibración (sin LLM)
```

### Evaluación con LLM-as-a-judge (DeepEval) y calibración del juez
El juez usa **otra clave y otro modelo** que el generador (riesgo de autopreferencia). En `.env`:
`JUDGE_API_KEY=...` y opcionalmente `JUDGE_MODEL` (por defecto `qwen/qwen3.8-27b`), `JUDGE_BASE_URL` (por defecto
`LLM_BASE_URL`), `JUDGE_MAX_TOKENS` (por defecto 900, por el límite de tokens de salida por minuto del plan gratuito de Groq).
```bash
python -m eval.deepeval_eval generar   # 15 salidas (5 preconsultas, 6 historias, 4 con errores a propósito) + planilla
python -m eval.deepeval_eval juzgar    # métricas DeepEval -> reports/deepeval.md (retoma si se corta: --solo retrieval|salidas)
# cada persona completa una copia de eval/calibracion/planilla_etiquetado.xlsx como etiquetas_<iniciales>.xlsx
python -m eval.deepeval_eval calibrar  # juez vs humanos -> reports/calibracion_juez.md
```

## Estructura
```
app.py · demo.py · setup_all.py
src/    config, database, ml, explain, global_explain, fairness, rag, nodes, pipeline, graph, llm, entrevista, casos,
        herramientas (tools), agente (revisión de evidencia), skills (carga de skills), historia (resumen de la historia),
        nota (borrador, verificación y guardado de la nota de preconsulta)
skills/ resumen-historia-clinica/SKILL.md + encabezado.md  <- formato del resumen de historia (editable sin tocar código)
        nota-clinica-consulta/SKILL.md + encabezado.md    <- formato de la nota de preconsulta
        revisar-evidencia-neumonia/SKILL.md               <- criterio, tools y tope de pasos del agente
ui/     comun, estado, paciente, medico, explica, historial <- pantallas de Streamlit
data/   generate_data.py, generate_notes.py, pacientes_sintetico.csv, pacientes.csv, notas_clinicas.csv, test_split.csv
eval/   cases.json, retrieval_gold.json (calibración), retrieval_benchmark.json (ciego), benchmark.py, run_eval.py,
        judge_prompt.md, juez.py, deepeval_eval.py, calibracion/ (salidas.json + planilla_etiquetado.xlsx)
tests/  test_verificador.py, test_entrevista.py, test_app.py
reports/ metricas_modelo.json, fairness.md/json, resultados_eval.md/json   <- evidencias de la validación
docs/   informe.md
```
## Datos y persistencia
- `data/pacientes_sintetico.csv`: 4000 filas generadas por `data/generate_data.py` (semilla fija).
- `data/notas_clinicas.csv`: 24 notas simuladas de 7 pacientes (`generate_notes.py`), con `nota_id`, `fecha` y `paciente_id`.
- `data/preconsulta.sqlite3`: SQLite se inicializa desde `pacientes.csv` y `notas_clinicas.csv`; guarda pacientes, notas,
  cada consulta con ficha, resultado y notas recuperadas, y las revisiones del profesional. Si el médico genera y guarda
  la nota nueva, queda vinculada a esa consulta (una por consulta) y las consultas posteriores pueden recuperarla con RAG. Se genera
  con `setup_all.py` y está ignorada por Git; las consultas y revisiones anteriores que queden en `runs/*.jsonl` no se importan.
- `data/pacientes_sintetico.csv` permanece como fuente tabular para entrenar y evaluar el modelo.

## Subir al repositorio
`models/*.joblib`, `runs/`, `.env` y `data/preconsulta.sqlite3` están en `.gitignore`; el modelo y la base se regeneran
con `python setup_all.py`.
Después de validar en tu entorno: `pip freeze > requirements.lock` y commitear ese archivo.
