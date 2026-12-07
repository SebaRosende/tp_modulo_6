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
  D --> E[resumir: plantilla o LLM]
  E --> V[verificar: probabilidad, clase, citas, faltantes]
  V --> G[Resumen para revisión + Revisado / Editar / Predicción incorrecta]
  G --> H[Al finalizar: LLM redacta y guarda una nota en el historial]
```
El modelo **no** se ejecuta cuando el paciente envía: primero el profesional revisa lo declarado (pantalla Médico).

## Interfaz
La app de Streamlit tiene cuatro pantallas, todas sobre el flujo real (modelo, RAG y verificación); en la barra
lateral se elige paciente, pantalla y variante.

| Pantalla | Variante | Qué hace |
|---|---|---|
| **Paciente** | A · Formulario | Valida cada campo al escribirlo (rango plausible), ofrece «¿Quisiste decir 37,9 °C?», campo vacío = no lo pudo medir. No muestra resultados. |
| | B · Chat | Entrevista guiada: pregunta de a un dato, valida, repregunta y arma la «Ficha para el médico» (`src/entrevista.py`, determinística). |
| **Médico** | (paso previo) | **Revisión previa a la predicción**: lo declarado, el estado de cada dato (válido / corregido / falta) y los datos del modelo editables. Recién al confirmar se ejecuta el flujo. |
| | A · Resumen y evidencia | Resumen en 4 bloques con chips de fuente + paneles Paciente / Clasificador / Historial. Botones Revisado / Editar / Predicción incorrecta (se guardan en SQLite). «← Volver a revisar datos» permite corregir y re-predecir; al finalizar, un LLM redacta la nota clínica y se agrega al historial. |
| | B · Nota clínica | El mismo resumen como nota, con las notas citadas al margen. |
| | C · Cómo se generó | Entradas, consulta y umbral del RAG, notas descartadas, instrucciones del generador y la verificación real. |
| **Explicabilidad** | A · Por variable | SHAP en escala de probabilidad; muestra que base + aportes = predicción. |
| | B · Reglas | Regla del paciente y árbol sustituto que imita al RandomForest (fidelidad en test). |
| | C · ¿Qué cambiaría? | Mueve valores y recalcula con el modelo real. |
| | D · Errores y fairness | Matriz de confusión por subgrupo (sexo, franja etaria) calculada sobre el test. |
| **Historial** | (sin variante) | Muestra todas las notas clínicas del paciente seleccionado, incluidas las notas LLM de consultas finalizadas, y marca cuáles recuperó el RAG para la consulta actual. «Generar resumen de la historia (LLM)» redacta un resumen con la skill `skills/resumen-historia-clinica/` (solo se muestra, no se guarda; requiere `LLM_API_KEY`). |

Enlaces directos: `http://localhost:8501/?screen=medico&v=A&caso=P001&demo=1`
(`screen` = paciente | medico | explica | historial; `v` = A–D cuando corresponde; `caso` = P001–P006; `demo=1` carga la ficha de ejemplo y ejecuta).

## Frameworks y qué función cumple cada uno
| Herramienta | Función |
|---|---|
| **scikit-learn** | Pipeline de ML (imputación + RandomForest), búsqueda de hiperparámetros, métricas, y TF-IDF del retriever |
| **SQLite (`sqlite3`)** | Base relacional local para pacientes, notas clínicas, consultas y revisiones; usa el módulo incluido con Python, sin servidor adicional |
| **LangGraph** | Orquesta el flujo como grafo con estado y ruteo condicional (`src/graph.py`) |
| **LangChain** (`langchain-openai`) | Llamada al LLM (OpenAI o Groq) para redactar el resumen y, al finalizar, la nota clínica que se guarda en el historial |
| **SHAP** | Explica cada predicción individual (qué variables empujaron la probabilidad) |
| **fairlearn** | Verificación cruzada de la brecha entre subgrupos (equalized odds) |
| **Streamlit** | Interfaz de prueba para la cátedra |
| DeepAgents | **No se usa**: el camino es fijo y conocido, por eso un workflow es más predecible y testeable que un agente libre |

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
El resumen previo puede usar una plantilla determinística si no hay LLM. Para **finalizar una consulta y guardar su nota
clínica**, sí se requiere `LLM_API_KEY`; sin esa clave, la interfaz no permite finalizar. Configura la variable en el
entorno o en un `.env` local. No se distribuye un `.env.example`; `.env` está ignorado por Git y no debe subirse al
repositorio.
Alternativa sin interfaz: `python demo.py` (corre los 8 casos preparados; `--llm` usa el LLM si hay clave).

## Cómo probar un caso exitoso y uno problemático (en la interfaz)
En la barra lateral elegí el paciente y tocá **Cargar ejemplo preparado** (o completá el formulario a mano).

| | Paciente | Qué pasa | Resultado esperado |
|---|---|---|---|
| Exitoso | `P001` | Va directo a la revisión del médico → **Confirmar datos y ejecutar predicción** | Probabilidad alta, clase positivo, cita la nota N002; falta «alergias a medicamentos» |
| Corrección de un dato | `P003` | El formulario marca 3,79 °C fuera de rango → **¿Quisiste decir 37,9 °C?** → Enviar → revisión → ejecutar | Pulso sin medir: el modelo corre igual y lo informa como faltante; «No se encontraron antecedentes relevantes» |
| Problemático | `P002` | Falta la SpO₂ | La revisión avisa que es obligatoria y el clasificador **no** se ejecuta |
| Chat | cualquiera | Paciente → B · Chat; probá «3.76» o «no lo puedo medir» | Repregunta / marca faltante y arma la ficha |

## Repetir la validación
```bash
python -m eval.run_eval            # 8 casos + retrieval + métricas del modelo -> reports/resultados_eval.md
python -m eval.run_eval --llm      # los mismos casos con el resumen generado por el LLM
python -m eval.run_eval --judge    # además, LLM-as-a-judge con la rúbrica de eval/judge_prompt.md
python -m tests.test_verificador   # el verificador detecta resúmenes defectuosos y citas a notas descartadas
python -m tests.test_entrevista    # el chat valida, sugiere correcciones y repregunta
python -m tests.test_app           # recorre la interfaz sin navegador (streamlit AppTest)
python -m tests.test_database      # comprueba la base SQLite y el guardado de consultas
python -m tests.test_llm           # comprueba la nota LLM con respuestas simuladas, sin llamadas externas
python -m tests.test_rag           # la tool de recuperación filtra por SQL, indexa solo al paciente y ve notas nuevas
python -m tests.test_historia      # tool de historia completa, skill y verificador del resumen (LLM simulado)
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
        herramientas (tools del agente), skills (carga de skills), historia (resumen de la historia clínica)
skills/ resumen-historia-clinica/SKILL.md + encabezado.md  <- formato del resumen de historia (editable sin tocar código)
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
- `data/notas_clinicas.csv`: 19 notas simuladas de 6 pacientes (`generate_notes.py`), con `nota_id`, `fecha` y `paciente_id`.
- `data/preconsulta.sqlite3`: SQLite se inicializa desde `pacientes.csv` y `notas_clinicas.csv`; guarda pacientes, notas,
  cada consulta con ficha, resultado y notas recuperadas, y las revisiones del profesional. Al finalizar, guarda una nota
  redactada por LLM y vinculada a esa consulta; las consultas posteriores también pueden recuperarla con RAG. Se genera
  con `setup_all.py` y está ignorada por Git; las consultas y revisiones anteriores que queden en `runs/*.jsonl` no se importan.
- `data/pacientes_sintetico.csv` permanece como fuente tabular para entrenar y evaluar el modelo.

## Subir al repositorio
`models/*.joblib`, `runs/`, `.env` y `data/preconsulta.sqlite3` están en `.gitignore`; el modelo y la base se regeneran
con `python setup_all.py`.
Después de validar en tu entorno: `pip freeze > requirements.lock` y commitear ese archivo.
