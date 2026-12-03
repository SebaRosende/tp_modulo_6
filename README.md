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
```
El modelo **no** se ejecuta cuando el paciente envía: primero el profesional revisa lo declarado (pantalla Médico).

## Interfaz
La app de Streamlit tiene tres pantallas con variantes, todas sobre el flujo real (modelo, RAG y verificación); en la barra
lateral se elige paciente, pantalla y variante.

| Pantalla | Variante | Qué hace |
|---|---|---|
| **Paciente** | A · Formulario | Valida cada campo al escribirlo (rango plausible), ofrece «¿Quisiste decir 37,9 °C?», campo vacío = no lo pudo medir. No muestra resultados. |
| | B · Chat | Entrevista guiada: pregunta de a un dato, valida, repregunta y arma la «Ficha para el médico» (`src/entrevista.py`, determinística). |
| **Médico** | (paso previo) | **Revisión previa a la predicción**: lo declarado, el estado de cada dato (válido / corregido / falta) y los datos del modelo editables. Recién al confirmar se ejecuta el flujo. |
| | A · Resumen y evidencia | Resumen en 4 bloques con chips de fuente + paneles Paciente / Clasificador / Historial. Botones Revisado / Editar / Predicción incorrecta (`runs/revisiones.jsonl`). «← Volver a revisar datos» permite corregir y re-predecir; tras la revisión, «Finalizar consulta y atender al siguiente paciente» limpia la sesión de ese paciente. |
| | B · Nota clínica | El mismo resumen como nota, con las notas citadas al margen. |
| | C · Cómo se generó | Entradas, consulta y umbral del RAG, notas descartadas, instrucciones del generador y la verificación real. |
| **Explicabilidad** | A · Por variable | SHAP en escala de probabilidad; muestra que base + aportes = predicción. |
| | B · Reglas | Regla del paciente y árbol sustituto que imita al RandomForest (fidelidad en test). |
| | C · ¿Qué cambiaría? | Mueve valores y recalcula con el modelo real. |
| | D · Errores y fairness | Matriz de confusión por subgrupo (sexo, franja etaria) calculada sobre el test. |

Enlaces directos: `http://localhost:8501/?screen=medico&v=A&caso=P001&demo=1`
(`screen` = paciente | medico | explica; `v` = A–D; `caso` = P001–P006; `demo=1` carga la ficha de ejemplo y ejecuta).

## Frameworks y qué función cumple cada uno
| Herramienta | Función |
|---|---|
| **scikit-learn** | Pipeline de ML (imputación + RandomForest), búsqueda de hiperparámetros, métricas, y TF-IDF del retriever |
| **LangGraph** | Orquesta el flujo como grafo con estado y ruteo condicional (`src/graph.py`) |
| **LangChain** (`langchain-openai`) | Llamada al LLM (OpenAI o Groq) para redactar el resumen, opcional |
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
El LLM es opcional: sin `LLM_API_KEY` se usa una plantilla determinística. Para habilitarlo, configura esa variable en el
entorno o crea un `.env` local con `LLM_API_KEY=...`. No se distribuye un `.env.example`; `.env` está ignorado por Git y
no debe subirse al repositorio.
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
```

## Estructura
```
app.py · demo.py · setup_all.py
src/    config, ml, explain, global_explain, fairness, rag, nodes, pipeline, graph, llm, entrevista, casos
ui/     comun, estado, paciente, medico, explica        <- pantallas de Streamlit
data/   generate_data.py, generate_notes.py, pacientes_sintetico.csv, pacientes.csv, notas_clinicas.csv, test_split.csv
eval/   cases.json, retrieval_gold.json, judge_prompt.md, run_eval.py
tests/  test_verificador.py, test_entrevista.py, test_app.py
reports/ metricas_modelo.json, fairness.md/json, resultados_eval.md/json   <- evidencias de la validación
docs/   informe.md
```
## Datos y persistencia
- `data/pacientes_sintetico.csv`: 4000 filas generadas por `data/generate_data.py` (semilla fija).
- `data/notas_clinicas.csv`: 19 notas simuladas de 6 pacientes (`generate_notes.py`), con `nota_id`, `fecha` y `paciente_id`.
- Persistencia: archivos CSV/joblib, bitácora de consultas `runs/consultas.jsonl` (incluye las correcciones) y de revisiones
  del profesional `runs/revisiones.jsonl` (ambas ignoradas por git). No se usa base NoSQL.

## Subir al repositorio
`models/*.joblib`, `runs/` y `.env` están en `.gitignore`; el modelo se regenera con `python setup_all.py`.
Después de validar en tu entorno: `pip freeze > requirements.lock` y commitear ese archivo.
