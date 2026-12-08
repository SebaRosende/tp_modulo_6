# Preconsulta · Neumonía

**TP Módulo 6 · Tema 1: Asistente para preparar una consulta médica**
**Grupo 6:** Paulo Manuel Alvarez, Juan Ignacio Martinez Abadias y Sebastian Rosende.

Prueba de concepto **académica**. El paciente completa un formulario o un chat guiado; el médico revisa los datos y
recién entonces corre el flujo: un clasificador de ML (RandomForest + SHAP), la recuperación de notas del historial del
paciente (RAG), un agente que revisa esa evidencia y un resumen verificado para revisión profesional. Si el médico lo
decide, un LLM redacta el borrador de una nota que el médico edita y guarda en el historial.

Todos los datos son **sintéticos** (historias clínicas simuladas). **No es una herramienta diagnóstica.** El diseño, la
evaluación y los hallazgos están en [docs/informe.md](docs/informe.md).

| Paciente · formulario | Paciente · chat guiado |
|---|---|
| ![Pantalla Paciente: formulario de preconsulta](docs/img/ui_paciente_01.png) | ![Pantalla Paciente: chat guiado](docs/img/ui_paciente_02.png) |

| Médico · resumen para revisión | Médico · clasificador y acciones de la consulta |
|---|---|
| ![Pantalla Médico: resumen con lo declarado por el paciente](docs/img/ui_medico_01.png) | ![Pantalla Médico: resultado del clasificador, antecedentes, faltantes y botones Generar nota nueva y Finalizar consulta](docs/img/ui_medico_02.png) |

| Médico · paneles Paciente, Clasificador e Historial | Historial del paciente |
|---|---|
| ![Pantalla Médico: paneles con Predicción incorrecta en el Clasificador y la decisión del agente](docs/img/ui_medico_03.png) | ![Pantalla Historial: notas del paciente y marca de recuperación por el RAG](docs/img/ui_historial.png) |

---

## Contenido

1. [Flujo](#flujo)
2. [Inicio rápido](#inicio-rápido)
3. [Cómo probarlo](#cómo-probarlo)
4. [Interfaz](#interfaz)
5. [Qué funciona con y sin clave de LLM](#qué-funciona-con-y-sin-clave-de-llm)
6. [Variables de entorno](#variables-de-entorno)
7. [Frameworks y qué función cumple cada uno](#frameworks-y-qué-función-cumple-cada-uno)
8. [Datos y persistencia](#datos-y-persistencia)
9. [Repetir la validación](#repetir-la-validación)
10. [Operación](#operación)
11. [Estructura del repositorio](#estructura-del-repositorio)

---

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
`LLM_API_KEY` el nodo no corre. El resto de las rutas las deciden reglas: pedir datos o predecir, informar o no
antecedentes, reemplazar por la plantilla un resumen del LLM que no pasa la verificación.

---

## Inicio rápido

**Requisitos:** Python **3.11 o superior** (probado con 3.11.9) y git. No hace falta Docker, una base de datos externa ni GPU. Para el
agente, la nota nueva y el resumen de la historia se necesita una clave de un LLM compatible con OpenAI (Groq u
OpenAI); sin clave, la app funciona igual con la plantilla y la búsqueda léxica.

### Linux

```bash
git clone https://github.com/SebaRosende/tp_modulo_6.git && cd tp_modulo_6
python3 -m venv .venv            # Debian/Ubuntu: si falla, sudo apt install python3-venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # y completar LLM_API_KEY (opcional, ver «Variables de entorno»)
python setup_all.py
streamlit run app.py             # http://localhost:8501
```

### macOS

```bash
# Si no tenés Python 3.11+: brew install python@3.13   (el python3 de Xcode suele ser 3.9)
git clone https://github.com/SebaRosende/tp_modulo_6.git && cd tp_modulo_6
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python setup_all.py
streamlit run app.py
```

### Windows (PowerShell)

```powershell
# Instalar Python 3.11+ desde python.org (marcar "Add python.exe to PATH") o: winget install Python.Python.3.13
git clone https://github.com/SebaRosende/tp_modulo_6.git; cd tp_modulo_6
py -3 -m venv .venv
# Si PowerShell bloquea el script de activación:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1          # en cmd.exe: .venv\Scripts\activate.bat
$env:PYTHONUTF8 = "1"                # evita errores de encoding (°, ₂, tildes) en la consola
pip install -r requirements.txt
Copy-Item .env.example .env
python setup_all.py
streamlit run app.py
```

> **Versiones exactas.** `requirements.txt` fija versiones mínimas. Para instalar exactamente las versiones con las que
> se probó el proyecto (Python 3.11.9), usá `pip install -r requirements.lock` en lugar de `requirements.txt`.

> Con el entorno virtual activado, `python` apunta al Python del `.venv` en los tres sistemas. Si no lo activás, usá
> `.venv/bin/python` (Linux/macOS) o `.venv\Scripts\python.exe` (Windows).

La primera instalación tarda unos minutos: `shap`, `deepeval` y `langchain` traen varias dependencias.

**Alternativa sin interfaz:** `python demo.py` corre los 9 casos preparados por consola (`--llm` usa el LLM si hay
clave).

---

## Cómo probarlo

Con la app levantada (`http://localhost:8501`), en la barra lateral elegí el paciente y tocá **Cargar ejemplo
preparado** (o completá el formulario a mano).

| | Paciente | Qué hacer | Resultado esperado |
|---|---|---|---|
| **Caso exitoso** | `P001` | Va directo a la revisión del médico → **Confirmar datos y ejecutar predicción** | Probabilidad 1,00, clase positivo, cita la nota N002; falta «alergias a medicamentos» |
| **Caso problemático** | `P002` | Falta la SpO₂ | La revisión avisa que es obligatoria y el clasificador **no** se ejecuta |
| Corrección de un dato | `P003` | El formulario marca 3,79 °C fuera de rango → **¿Quisiste decir 37,9 °C?** → Enviar → revisión → ejecutar | Pulso sin medir: el modelo corre igual y lo informa como faltante; «No se encontraron antecedentes relevantes» |
| Decisión del agente (requiere `LLM_API_KEY`) | `P007` | Revisión → ejecutar con LLM | El agente consulta la historia, descarta N023 («se descarta neumonía») y agrega N020 («NAC»): el resumen cita N020 y N022. Se ve en Médico A y C, y en Historial |
| Nota nueva (requiere `LLM_API_KEY`) | cualquiera con predicción | **Generar nota nueva** → editar el borrador → **Guardar en el historial** | La nota aparece en Historial con su encabezado; el botón pasa a «Nota guardada (N…)» |
| Chat | cualquiera | Paciente → B · Chat; probá «3.76» o «no lo puedo medir» | Repregunta o marca el dato como faltante, y arma la ficha |

**Enlaces directos** (útiles para una demo): `http://localhost:8501/?screen=medico&v=A&caso=P001&demo=1`.
Parámetros: `screen` = `paciente|medico|explica|historial`; `v` = `A`–`D` cuando corresponde; `caso` = `P001`–`P007`;
`demo=1` carga la ficha de ejemplo y ejecuta la predicción sin LLM.

---

## Interfaz

La app de Streamlit tiene cuatro pantallas, todas sobre el flujo real (modelo, RAG, agente y verificación). En la
barra lateral se elige paciente, pantalla y variante.

| Pantalla | Variante | Qué hace |
|---|---|---|
| **Paciente** | A · Formulario | Valida cada campo al escribirlo (rango plausible), ofrece «¿Quisiste decir 37,9 °C?»; campo vacío = no lo pudo medir. No muestra resultados. |
| | B · Chat | Entrevista guiada: pregunta de a un dato, valida, repregunta y arma la «Ficha para el médico» (`src/entrevista.py`, determinística). |
| **Médico** | (paso previo) | **Revisión previa a la predicción**: lo declarado, el estado de cada dato (válido / corregido / falta) y los datos del modelo, editables. Recién al confirmar se ejecuta el flujo. |
| | A · Resumen y evidencia | Resumen en 4 bloques con chips de fuente y paneles Paciente / Clasificador / Historial. **Predicción incorrecta** está en el panel Clasificador (comentario opcional; se guarda en SQLite y entra a la nota). Al pie del resumen: **Generar nota nueva** (el LLM redacta un borrador con la skill `nota-clinica-consulta`; el médico lo edita y lo guarda en el historial; una nota por consulta) y **Finalizar consulta y atender al siguiente** (no genera ni guarda nota). Si hay motivos para documentar (estimación positiva, predicción marcada como incorrecta, evidencia que agregó o descartó el agente), se muestran y el botón de la nota se resalta. «← Volver a revisar datos» permite corregir y volver a predecir. |
| | B · Nota clínica | El mismo resumen como nota, con las notas citadas al margen y los mismos botones. |
| | C · Cómo se generó | Entradas, consulta y umbral del RAG, notas descartadas, la traza del agente (tools que llamó y decisiones con motivo), instrucciones del generador y la verificación. |
| **Explicabilidad** | A · Por variable | SHAP en escala de probabilidad; muestra que base + aportes = predicción. |
| | B · Reglas | Regla del paciente y árbol sustituto que imita al RandomForest (fidelidad en test). |
| | C · ¿Qué cambiaría? | Mueve valores y recalcula con el modelo real. |
| | D · Errores y fairness | Matriz de confusión por subgrupo (sexo, franja etaria) calculada sobre el test. |
| **Historial** | (sin variante) | Todas las notas del paciente, incluidas las notas guardadas en consultas anteriores. Marca cuáles recuperó el RAG para la consulta actual y cuáles agregó o descartó el agente. **Generar resumen de la historia (LLM)** redacta un resumen con la skill `resumen-historia-clinica` (solo se muestra, no se guarda). |

---

## Qué funciona con y sin clave de LLM

| Funcionalidad | Sin `LLM_API_KEY` | Con `LLM_API_KEY` |
|---|---|---|
| Formulario, chat, revisión del médico, predicción, SHAP, RAG | ✅ | ✅ |
| Revisión de evidencia (agente) | no corre: se usa la búsqueda léxica | ✅ |
| Resumen para revisión | plantilla determinística | LLM (verificado; si falla la verificación, vuelve a la plantilla) |
| Predicción incorrecta y **Finalizar consulta** | ✅ | ✅ |
| **Generar nota nueva** | ❌ (botón deshabilitado) | ✅ |
| Resumen de la historia clínica (pantalla Historial) | ❌ | ✅ |
| `python demo.py --llm`, `eval.run_eval --llm/--judge` | ❌ | ✅ |
| `eval.deepeval_eval juzgar` | ❌ | requiere además `JUDGE_API_KEY` |

---

## Variables de entorno

Se leen de un archivo `.env` en la raíz (con `python-dotenv`) o del entorno del sistema; las del sistema tienen
prioridad. Plantilla: [.env.example](.env.example). `.env` está en `.gitignore`: **nunca subir claves al repositorio**.

| Variable | Default | Para qué |
|---|---|---|
| `LLM_API_KEY` | *(vacía)* | Clave del LLM generador. Habilita el agente, el resumen con LLM, la nota nueva y el resumen de historia. |
| `LLM_MODEL` | `gpt-4o-mini` | Modelo del generador. Con Groq: `openai/gpt-oss-120b` (el usado en la evaluación). |
| `LLM_BASE_URL` | *(vacía = OpenAI)* | Endpoint compatible con OpenAI. Groq: `https://api.groq.com/openai/v1`. |
| `JUDGE_API_KEY` | *(vacía)* | Clave del LLM juez de DeepEval. Conviene que sea otra cuenta u otro proveedor. |
| `JUDGE_MODEL` | `qwen/qwen3.8-27b` | Modelo juez; conviene otra familia que el generador. |
| `JUDGE_BASE_URL` | `LLM_BASE_URL` | Endpoint del juez. |
| `JUDGE_MAX_TOKENS` | `900` | Tope de salida por llamada (límite por minuto del plan gratuito de Groq). |
| `JUDGE_REASONING_EFFORT` | `none` | Se envía al modelo juez; `omitir` no envía el parámetro. |
| `PRECONSULTA_DB_PATH` | `data/preconsulta.sqlite3` | Ruta de la base. Sirve para levantar una instancia con una base descartable. |
| `RETRIEVER` | `tfidf` | Backend del RAG. `st` usa embeddings multilingües (requiere `pip install sentence-transformers`, que instala PyTorch; la primera vez descarga el modelo). |

Perfiles típicos:

```dotenv
# Groq (plan gratuito)
LLM_API_KEY=gsk_...
LLM_MODEL=openai/gpt-oss-120b
LLM_BASE_URL=https://api.groq.com/openai/v1

# OpenAI
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=
```

> La clave, el modelo y el endpoint tienen que ser del mismo proveedor: una clave de Groq (`gsk_...`) sin
> `LLM_BASE_URL` va a la API de OpenAI y falla con `401`.

---

## Frameworks y qué función cumple cada uno

| Herramienta | Función |
|---|---|
| **scikit-learn** | Pipeline de ML (imputación + RandomForest), búsqueda de hiperparámetros, métricas y TF-IDF del retriever |
| **LangGraph** | Orquesta el flujo como grafo con estado y ruteo condicional (`src/graph.py`): pedir datos o predecir, y con o sin el nodo del agente |
| **LangChain** (`langchain-openai`) | Llamadas al LLM (OpenAI o Groq) para el resumen, el borrador de la nota y el resumen de historia; tools (`StructuredTool`) y `bind_tools` para el agente |
| **Skills** (`skills/*/SKILL.md`, `src/skills.py`) | Instrucciones en markdown con metadatos que también lee el código: formato del resumen de historia, de la nota y criterio, tools y tope de pasos del agente |
| **SQLite** (`sqlite3`) | Base relacional local: pacientes, notas, consultas, revisiones y notas guardadas; sin servidor |
| **SHAP** | Explica cada predicción individual (qué variables empujaron la probabilidad) |
| **fairlearn** | Verificación cruzada de la brecha entre subgrupos (equalized odds) |
| **DeepEval** | LLM-as-a-judge para la evaluación, calibrado contra etiquetas de personas |
| **Streamlit** | Interfaz de prueba |
| DeepAgents | **No se usa**: el camino es conocido y el agente tiene una sola decisión acotada (qué evidencia usar), que se resuelve con un bucle propio sobre `bind_tools`, más fácil de controlar y testear |

Sin `langgraph`, el mismo flujo corre con `src/pipeline.py` (mismos nodos). Sin `shap` hay un respaldo de Shapley
exacto. Sin clave de LLM, el resumen se genera con una plantilla determinística.

---

## Datos y persistencia

`streamlit run app.py` levanta **un solo proceso**: el servidor de Streamlit en `http://localhost:8501`. No hay
servicios auxiliares: la base es un archivo SQLite y el modelo un archivo `joblib`, ambos locales.

| Componente | Dónde vive | Cómo se crea | ¿Se versiona? |
|---|---|---|---|
| Interfaz web (Streamlit) | proceso local, puerto **8501** | `streamlit run app.py` | — |
| Flujo (LangGraph) | dentro del proceso | se arma al importar; sin `langgraph` usa `src/pipeline.py` | — |
| Base SQLite: pacientes, notas, consultas, revisiones | `data/preconsulta.sqlite3` | `setup_all.py`, o sola en el primer acceso | No (`.gitignore`) |
| Modelo RandomForest | `models/modelo.joblib` | `setup_all.py`, o se entrena solo si falta | No (`.gitignore`) |
| Datos sintéticos (CSV) | `data/*.csv` | `data/generate_data.py`, `data/generate_notes.py` | Sí |
| Métricas, fairness y resultados de la evaluación | `reports/` | `setup_all.py`, `eval/*` | Sí |
| LLM generador (externo, opcional) | API de Groq u OpenAI | variables `LLM_*` | — |
| LLM juez (externo, solo evaluación) | API de Groq u OpenAI | variables `JUDGE_*` | — |

Qué hace `python setup_all.py`, en orden:

1. Genera `data/pacientes_sintetico.csv` (4000 filas, semilla fija, variable objetivo `neumonia`) y
   `data/pacientes.csv` + `data/notas_clinicas.csv` (7 pacientes, 24 notas simuladas con identificador y fecha).
2. Crea o actualiza `data/preconsulta.sqlite3` con esos pacientes y notas (las consultas ya guardadas se conservan).
3. Entrena el modelo y escribe `models/modelo.joblib`, `data/test_split.csv` y `reports/metricas_modelo.json`.
4. Calcula fairness por subgrupo y escribe `reports/fairness.{json,md}`.

Usa semilla fija: los CSV, el modelo y el fairness salen iguales. Lo único que suele cambiar es el último decimal de
algunas métricas del baseline en `reports/metricas_modelo.json`, según la versión de las librerías; si no querés
commitear ese cambio, descartalo con `git checkout -- reports/metricas_modelo.json`.

En la base se guarda cada consulta (ficha, resultado, notas usadas como evidencia y la traza del agente), las marcas
del profesional y, si el médico la guarda, la nota de la consulta (una por consulta). Las notas guardadas quedan
disponibles para el RAG y el agente en las consultas siguientes.

---

## Repetir la validación

### Tests

No llaman a servicios externos (el LLM se simula) y los que tocan la base usan una SQLite temporal: no ensucian
`data/preconsulta.sqlite3`.

```bash
python -m pytest tests -q          # los 30 tests (menos de 1 min; la mayor parte es la interfaz)
python -m pytest tests/test_app.py # uno solo
python -m tests.test_app           # cada archivo también corre sin pytest
```

Si `pytest` no está instalado: `pip install pytest`, o usá la forma `python -m tests.<archivo>`.

| Archivo | Qué cubre |
|---|---|
| `tests/test_app.py` | Recorre la interfaz sin navegador (`streamlit.testing.AppTest`): caso exitoso, corrección, dato faltante, volver a predecir, predicción incorrecta, nota nueva (borrador, edición, guardado), finalizar sin nota, chat e historial. |
| `tests/test_agente.py` | Agente de revisión de evidencia: acepta, descarta, consulta la historia y agrega; rechaza notas que no vio; tope de pasos; alternativa sin LLM o con falla del LLM. |
| `tests/test_llm.py` | Nota de preconsulta: skill, verificación, edición del profesional, una nota por consulta y sugerencia de documentar. |
| `tests/test_database.py` | Siembra de la SQLite y ciclo de vida de una consulta (guardar, revisar, nota, cerrar sin nota). |
| `tests/test_entrevista.py` | Chat guiado: valida, sugiere correcciones, repregunta, marca faltantes. |
| `tests/test_verificador.py` | El verificador detecta probabilidades mal copiadas y citas a notas ajenas o descartadas. |
| `tests/test_rag.py` | La tool de recuperación filtra por paciente en SQL y ve notas nuevas. |
| `tests/test_historia.py` | Tool de historia completa, skill de formato y verificador del resumen de historia. |
| `tests/test_evaluacion.py` | Métricas de recuperación, perturbaciones, planilla y calibración del juez (sin LLM). |

### Evaluación

Estos comandos **sobrescriben archivos versionados en `reports/`**: antes de commitear, revisá el diff. Las
evaluaciones que usan la base trabajan sobre una SQLite temporal, así que no tocan la de la app.

| Comando | Necesita | Qué hace | Salida |
|---|---|---|---|
| `python -m eval.run_eval` | — | Métricas del modelo, retrieval (calibración, demo del agente y conjunto ciego) y los 9 casos del flujo. | `reports/resultados_eval.{md,json}` |
| `python -m eval.run_eval --llm` | `LLM_API_KEY` | Lo mismo con el LLM: resumen del LLM, agente en los casos (con las tools esperadas) y retrieval con y sin agente. | ídem |
| `python -m eval.run_eval --judge` | `LLM_API_KEY` | Agrega LLM-as-a-judge con la rúbrica `eval/judge_prompt.md`. | ídem |
| `python -m eval.deepeval_eval generar` | `LLM_API_KEY` | 15 salidas del generador (5 preconsultas, 6 historias, 4 con errores a propósito) y la planilla de etiquetado. | `eval/calibracion/` |
| `python -m eval.deepeval_eval juzgar` | `JUDGE_API_KEY` | Métricas de DeepEval. Retoma si se corta. Opciones: `--solo retrieval\|salidas`, `--repeticiones N`, `--rehacer`. | `reports/deepeval*.{md,json}` |
| `python -m eval.deepeval_eval reporte` | — | Rearma `reports/deepeval.md` con los resultados ya guardados. | `reports/deepeval.md` |
| `python -m eval.deepeval_eval calibrar` | — | Compara el juez con `eval/calibracion/etiquetas_*.xlsx` (cada persona etiqueta una copia de la planilla). | `reports/calibracion_juez.md` |

Cada caso de `eval/cases.json` registra la entrada, el resultado esperado, la salida observada y la validación. Los
resultados y su análisis están en `reports/` y en las secciones 5 y 6 de [docs/informe.md](docs/informe.md).

---

## Operación

### Reiniciar el estado de la demo

Las consultas, revisiones y notas guardadas se acumulan en `data/preconsulta.sqlite3`. Para volver al estado inicial:

```bash
rm data/preconsulta.sqlite3            # Windows: Remove-Item data\preconsulta.sqlite3
python setup_all.py                    # o volver a levantar la app: la base se recrea sola
```

Para probar algo sin tocar la base de siempre, usá una base descartable:

```bash
PRECONSULTA_DB_PATH=/tmp/demo.sqlite3 streamlit run app.py --server.port 8502
# Windows: $env:PRECONSULTA_DB_PATH="$env:TEMP\demo.sqlite3"; streamlit run app.py --server.port 8502
```

### Chequeo rápido después de instalar

```bash
python setup_all.py && python -m pytest tests -q && python demo.py | head -40
```

Si los tres pasos terminan sin error, la instalación está bien. Después levantá la app y abrí el enlace directo de
P001: tiene que mostrar probabilidad 1,00, clase positivo y la nota N002 citada.

### Problemas frecuentes

| Síntoma | Causa probable | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Se ejecutó desde otra carpeta o como `python tests/test_x.py`. | Correr desde la raíz del repo y con `python -m ...`. |
| `TypeError: unsupported operand type(s) for \|` al importar | Python < 3.10. | Usar Python 3.11+ y recrear el `.venv`. |
| **Generar nota nueva** está deshabilitado | Falta `LLM_API_KEY` (la pantalla lo avisa). | Completar `.env` y reiniciar Streamlit (el `.env` se lee al arrancar). |
| `401 Unauthorized` o `model not found` | Clave, modelo y endpoint de proveedores distintos (por ejemplo, clave de Groq sin `LLM_BASE_URL`). | Revisar que las variables `LLM_*` sean del mismo proveedor (ver perfiles). |
| El panel del agente dice que no llegó a decidir (`429`) | Límite por minuto del plan gratuito de Groq. | Esperar y volver a ejecutar; mientras tanto el resumen usa la búsqueda léxica. |
| `429 Too Many Requests` en `deepeval_eval juzgar` | Límite del plan gratuito. | Esperar y volver a correr: retoma donde quedó. Bajar `JUDGE_MAX_TOKENS` si persiste. |
| `Port 8501 is already in use` | Otra instancia de Streamlit abierta. | Cerrarla o usar `--server.port 8502`. |
| `database is locked` | Dos procesos escribiendo la misma SQLite (app + `demo.py`). | Cerrar uno, o darle a cada uno su `PRECONSULTA_DB_PATH`. |
| `UnicodeEncodeError` en consola (Windows) | Consola en cp1252. | `$env:PYTHONUTF8 = "1"` antes de correr. |
| `Activate.ps1 cannot be loaded` (Windows) | Política de ejecución de PowerShell. | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`. |
| Cambié el modelo o los datos y la app sigue igual | Streamlit cachea recursos. | Menú ⋮ → *Clear cache*, o reiniciar el proceso. |

### Qué no subir al repositorio

Ya están en `.gitignore`: `.env`, `.venv/`, `models/*.joblib`, `data/preconsulta.sqlite3`, `runs/`, `.deepeval/`. Todo
eso se regenera con `python setup_all.py` o se recrea solo. Si actualizás dependencias y todo sigue pasando, regenerá
el lock con `pip freeze > requirements.lock` (conservando el encabezado).

---

## Estructura del repositorio

```
app.py · demo.py · setup_all.py · requirements.txt · requirements.lock · .env.example
src/      config, database, ml, explain, global_explain, fairness, rag, nodes, pipeline, graph, llm, entrevista, casos,
          herramientas (tools), agente (revisión de evidencia), skills (carga de skills),
          historia (resumen de la historia), nota (borrador, verificación y guardado de la nota)
skills/   revisar-evidencia-neumonia/SKILL.md                <- criterio, tools y tope de pasos del agente
          nota-clinica-consulta/SKILL.md + encabezado.md     <- formato de la nota de preconsulta
          resumen-historia-clinica/SKILL.md + encabezado.md  <- formato del resumen de historia
ui/       comun, estado, paciente, medico, explica, historial <- pantallas de Streamlit
data/     generate_data.py, generate_notes.py, pacientes_sintetico.csv, pacientes.csv, notas_clinicas.csv, test_split.csv
eval/     cases.json, retrieval_gold.json (calibración y demo del agente), retrieval_benchmark.json (ciego),
          benchmark.py, run_eval.py, judge_prompt.md, juez.py, deepeval_eval.py,
          calibracion/ (salidas.json, planilla_etiquetado.xlsx, etiquetas_*.xlsx)
tests/    test_app, test_agente, test_llm, test_database, test_entrevista, test_verificador, test_rag,
          test_historia, test_evaluacion
reports/  metricas_modelo.json, fairness.{md,json}, resultados_eval.{md,json}, deepeval.md, calibracion_juez.md
docs/     informe.md (problema, decisiones, evaluación, hallazgos y limitaciones) · img/ (capturas)
```
