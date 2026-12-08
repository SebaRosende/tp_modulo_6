# Preconsulta · Neumonía: guía operativa

Asistente de preconsulta (prueba de concepto académica, Tema 1 del TP Módulo 6). El paciente completa un formulario o
un chat guiado; el médico revisa los datos y recién entonces corre el flujo: un clasificador de ML (RandomForest +
SHAP), la recuperación de notas del historial del paciente (RAG) y un resumen verificado para revisión. Al finalizar la
consulta, un LLM redacta una nota clínica que queda en el historial.

Todos los datos son **sintéticos**. No es una herramienta diagnóstica. El diseño y la evaluación se describen en
[README.md](README.md) y [docs/informe.md](docs/informe.md); este documento cubre solo cómo instalar, levantar y operar
el proyecto.

| Revisión del médico (P001, `?screen=medico&v=A&caso=P001&demo=1`) | Formulario del paciente (P003) |
|---|---|
| ![Pantalla Médico: resumen para revisión con evidencia](docs/img/ui-medico.png) | ![Pantalla Paciente: formulario de preconsulta](docs/img/ui-paciente.png) |

---

## Inicio rápido

**Requisitos:** Python **3.11 o superior** (desarrollado y probado con 3.13) y git. No hace falta Docker, una base de
datos externa ni GPU. Para finalizar consultas se necesita una clave de un LLM compatible con OpenAI (Groq u OpenAI).

### Linux

```bash
git clone <URL_DEL_REPO> tp_modulo_6 && cd tp_modulo_6
python3 -m venv .venv            # Debian/Ubuntu: si falla, sudo apt install python3-venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # y completar LLM_API_KEY (opcional, ver abajo)
python setup_all.py
streamlit run app.py             # http://localhost:8501
```

### macOS

```bash
# Si no tenés Python 3.11+: brew install python@3.13   (el python3 de Xcode suele ser 3.9)
git clone <URL_DEL_REPO> tp_modulo_6 && cd tp_modulo_6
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
git clone <URL_DEL_REPO> tp_modulo_6; cd tp_modulo_6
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

> Con el entorno virtual activado, `python` apunta al Python del `.venv` en los tres sistemas. Si no lo activás, usá
> `.venv/bin/python` (Linux/macOS) o `.venv\Scripts\python.exe` (Windows).

La primera instalación tarda unos minutos: `shap`, `deepeval` y `langchain` traen varias dependencias.

---

## Qué levanta

`streamlit run app.py` levanta **un solo proceso**: el servidor de Streamlit en `http://localhost:8501`. No hay
servicios auxiliares: la base es un archivo SQLite y el modelo un archivo `joblib`, ambos locales.

| Componente | Dónde vive | Cómo se crea | ¿Se versiona? |
|---|---|---|---|
| Interfaz web (Streamlit) | proceso local, puerto **8501** | `streamlit run app.py` | — |
| Flujo del agente (LangGraph) | dentro del proceso | se arma al importar; sin `langgraph` usa `src/pipeline.py` | — |
| Base SQLite: pacientes, notas, consultas, revisiones | `data/preconsulta.sqlite3` | `setup_all.py`, o sola en el primer acceso | No (`.gitignore`) |
| Modelo RandomForest | `models/modelo.joblib` | `setup_all.py`, o se entrena solo si falta | No (`.gitignore`) |
| Datos sintéticos (CSV) | `data/*.csv` | `data/generate_data.py`, `data/generate_notes.py` | Sí |
| Métricas y fairness | `reports/` | `setup_all.py`, `eval/*` | Sí |
| LLM generador (externo, opcional) | API de Groq u OpenAI | variables `LLM_*` | — |
| LLM juez (externo, solo evaluación) | API de Groq u OpenAI | variables `JUDGE_*` | — |

Qué hace `python setup_all.py`, en orden:
1. Genera `data/pacientes_sintetico.csv` (4000 filas, semilla fija) y `data/pacientes.csv` + `data/notas_clinicas.csv`
   (6 pacientes, 19 notas).
2. Crea o actualiza `data/preconsulta.sqlite3` con esos pacientes y notas (las consultas ya guardadas se conservan).
3. Entrena el modelo y escribe `models/modelo.joblib`, `data/test_split.csv` y `reports/metricas_modelo.json`.
4. Calcula fairness por subgrupo y escribe `reports/fairness.{json,md}`.

Usa semilla fija: los CSV, el modelo y el fairness salen iguales. Lo único que suele cambiar es el último decimal de
algunas métricas del baseline en `reports/metricas_modelo.json`, según la versión de las librerías. Si no querés
commitear ese cambio, descartalo con `git checkout -- reports/metricas_modelo.json`.

### Qué funciona con y sin clave de LLM

| Funcionalidad | Sin `LLM_API_KEY` | Con `LLM_API_KEY` |
|---|---|---|
| Formulario, chat, revisión del médico, predicción, SHAP, RAG | ✅ | ✅ |
| Resumen para revisión | plantilla determinística | LLM (verificado; si falla la verificación, vuelve a la plantilla) |
| **Finalizar consulta** (nota clínica en el historial) | ❌ bloqueado en la UI | ✅ |
| Resumen de la historia clínica (pantalla Historial) | ❌ | ✅ |
| `python demo.py --llm`, `eval.run_eval --llm/--judge` | ❌ | ✅ |
| `eval.deepeval_eval juzgar` | ❌ | requiere además `JUDGE_API_KEY` |

---

## Variables de entorno

Se leen de un archivo `.env` en la raíz (vía `python-dotenv`) o del entorno del sistema; las del sistema tienen
prioridad. Plantilla: [.env.example](.env.example). `.env` está en `.gitignore`.

| Variable | Default | Para qué |
|---|---|---|
| `LLM_API_KEY` | *(vacía)* | Clave del LLM generador. Habilita el resumen con LLM, finalizar consultas y el resumen de historia. |
| `LLM_MODEL` | `gpt-4o-mini` | Modelo del generador. Con Groq: `openai/gpt-oss-120b`. |
| `LLM_BASE_URL` | *(vacía = OpenAI)* | Endpoint compatible con OpenAI. Groq: `https://api.groq.com/openai/v1`. |
| `JUDGE_API_KEY` | *(vacía)* | Clave del LLM juez de DeepEval. Conviene que sea otra cuenta u otro proveedor. |
| `JUDGE_MODEL` | `qwen/qwen3.8-27b` | Modelo juez; conviene otra familia que el generador. |
| `JUDGE_BASE_URL` | `LLM_BASE_URL` | Endpoint del juez. |
| `JUDGE_MAX_TOKENS` | `900` | Tope de salida por llamada (límite por minuto del plan gratuito de Groq). |
| `JUDGE_REASONING_EFFORT` | `none` | Se envía al modelo juez; `omitir` no envía el parámetro. |
| `PRECONSULTA_DB_PATH` | `data/preconsulta.sqlite3` | Ruta de la base. Sirve para levantar una instancia con una base descartable. |
| `RETRIEVER` | `tfidf` | Backend del RAG. `st` usa embeddings multilingües (requiere `pip install sentence-transformers`, que instala PyTorch; la primera vez descarga el modelo de embeddings). |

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

---

## Scripts

### Aplicación y datos

| Comando | Qué hace | Escribe en |
|---|---|---|
| `python setup_all.py` | Prepara todo desde cero: datos, base, modelo y fairness. | `data/`, `models/`, `reports/` |
| `streamlit run app.py` | Interfaz web. Opciones útiles: `--server.port 8502`, `--server.headless true`. | `data/preconsulta.sqlite3` |
| `python demo.py` | Corre los 8 casos de `eval/cases.json` por consola, sin interfaz. `--llm` usa el LLM. | `data/preconsulta.sqlite3` |
| `python data/generate_data.py` | Solo regenera el dataset sintético de entrenamiento. | `data/pacientes_sintetico.csv` |
| `python data/generate_notes.py` | Solo regenera pacientes y notas simuladas. | `data/pacientes.csv`, `data/notas_clinicas.csv` |

Enlaces directos a una pantalla (útil para demos):
`http://localhost:8501/?screen=medico&v=A&caso=P001&demo=1`. Parámetros: `screen` = `paciente|medico|explica|historial`,
`v` = `A`–`D`, `caso` = `P001`–`P006`; `demo=1` carga la ficha de ejemplo y ejecuta la predicción sin LLM.

### Tests

No llaman a servicios externos (el LLM se simula), y los que tocan la base usan una SQLite temporal: no ensucian
`data/preconsulta.sqlite3`.

```bash
python -m pytest tests -q          # los 22 tests, ~10 s
python -m pytest tests/test_app.py # uno solo
python -m tests.test_app           # cada archivo también corre sin pytest
```

`pytest` no está en `requirements.txt`: lo instala `deepeval` como dependencia. Si no lo tenés, usá
`pip install pytest` o la forma `python -m tests.<archivo>`.

| Archivo | Qué cubre |
|---|---|
| `tests/test_app.py` | Recorre la interfaz sin navegador (`streamlit.testing.AppTest`): caso exitoso, corrección, dato faltante, re-predicción, chat, historial. |
| `tests/test_database.py` | Siembra de la SQLite y ciclo de vida de una consulta (guardar, revisar, nota). |
| `tests/test_entrevista.py` | Chat guiado: valida, sugiere correcciones, repregunta, marca faltantes. |
| `tests/test_verificador.py` | El verificador detecta probabilidades mal copiadas y citas a notas ajenas o descartadas. |
| `tests/test_llm.py` | Nota clínica LLM con respuestas simuladas; rechaza salidas que no pasan la verificación. |
| `tests/test_rag.py` | La tool de recuperación filtra por paciente en SQL y ve notas nuevas. |
| `tests/test_historia.py` | Tool de historia completa, skill de formato y verificador del resumen de historia. |
| `tests/test_evaluacion.py` | Métricas de recuperación, perturbaciones, planilla y calibración del juez (sin LLM). |

### Evaluación

Estos comandos **sobrescriben archivos versionados en `reports/`**. Antes de commitear, revisá el diff.

| Comando | Necesita | Qué hace | Salida |
|---|---|---|---|
| `python -m eval.run_eval` | — | Métricas del modelo, retrieval (calibración + ciego) y los 8 casos del agente. | `reports/resultados_eval.{md,json}` |
| `python -m eval.run_eval --llm` | `LLM_API_KEY` | Lo mismo, con el resumen generado por el LLM. | ídem |
| `python -m eval.run_eval --judge` | `LLM_API_KEY` | Agrega LLM-as-a-judge con la rúbrica `eval/judge_prompt.md`. | ídem |
| `python -m eval.deepeval_eval generar` | `LLM_API_KEY` | 15 salidas del generador y la planilla de etiquetado. | `eval/calibracion/` |
| `python -m eval.deepeval_eval juzgar` | `JUDGE_API_KEY` | Métricas DeepEval. Retoma si se corta. Opciones: `--solo retrieval\|salidas`, `--repeticiones N`, `--rehacer`. | `reports/deepeval*.{md,json}` |
| `python -m eval.deepeval_eval reporte` | — | Rearma `reports/deepeval.md` con los resultados ya guardados. | `reports/deepeval.md` |
| `python -m eval.deepeval_eval calibrar` | — | Compara el juez con `eval/calibracion/etiquetas_*.xlsx`. | `reports/calibracion_juez.md` |

Las evaluaciones que usan la base trabajan sobre una SQLite temporal, así que no tocan la de la app.

---

## Operación del día a día

### Reiniciar el estado de la demo

Las consultas, revisiones y notas LLM se acumulan en `data/preconsulta.sqlite3`. Para volver al estado inicial:

```bash
rm data/preconsulta.sqlite3            # Windows: Remove-Item data\preconsulta.sqlite3
python setup_all.py                    # o simplemente volver a levantar la app: la base se recrea sola
```

Para probar algo sin tocar la base de siempre, usá una base descartable:

```bash
PRECONSULTA_DB_PATH=/tmp/demo.sqlite3 streamlit run app.py --server.port 8502
# Windows: $env:PRECONSULTA_DB_PATH="$env:TEMP\demo.sqlite3"; streamlit run app.py --server.port 8502
```

### Chequeo rápido después de instalar (smoke test, ~1 minuto)

```bash
python setup_all.py && python -m pytest tests -q && python demo.py | head -40
```

Si los tres pasos terminan sin error, la instalación está bien. Después, levantá la app y abrí el enlace directo de P001:
tiene que mostrar probabilidad 1,00, clase positivo y la nota N002 citada, como en la captura de arriba.

### Problemas frecuentes

| Síntoma | Causa probable | Solución |
|---|---|---|
| `ModuleNotFoundError: No module named 'src'` | Se ejecutó desde otra carpeta o como `python tests/test_x.py`. | Correr desde la raíz del repo y con `python -m ...`. |
| `TypeError: unsupported operand type(s) for \|` al importar | Python < 3.10. | Usar Python 3.11+ y recrear el `.venv`. |
| El botón **Finalizar consulta** está deshabilitado | Falta `LLM_API_KEY` (la pantalla lo avisa). | Completar `.env` y reiniciar Streamlit (el `.env` se lee al arrancar). |
| `401 Unauthorized` o `model not found` al generar | Clave, modelo y endpoint de proveedores distintos (p. ej. clave de Groq sin `LLM_BASE_URL`). | Revisar que `LLM_*` correspondan al mismo proveedor (ver perfiles). |
| `429 Too Many Requests` en `deepeval_eval juzgar` | Límite del plan gratuito. | Esperar y volver a correr: retoma donde quedó. Bajar `JUDGE_MAX_TOKENS` si persiste. |
| `Port 8501 is already in use` | Otra instancia de Streamlit abierta. | Cerrarla o usar `--server.port 8502`. |
| `database is locked` | Dos procesos escribiendo la misma SQLite (app + `demo.py`). | Cerrar uno, o darle a cada uno su `PRECONSULTA_DB_PATH`. |
| `UnicodeEncodeError` en consola (Windows) | Consola en cp1252. | `$env:PYTHONUTF8 = "1"` antes de correr. |
| `Activate.ps1 cannot be loaded` (Windows) | Política de ejecución de PowerShell. | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`. |
| Cambié el modelo o los datos y la app sigue igual | Streamlit cachea recursos. | Menú ⋮ → *Clear cache*, o reiniciar el proceso. |

### Qué no subir al repositorio

Ya están en `.gitignore`: `.env`, `.venv/`, `models/*.joblib`, `data/preconsulta.sqlite3`, `runs/`, `.deepeval/`. Todo
eso se regenera con `python setup_all.py` o se recrea solo. Para congelar versiones exactas una vez validado el
entorno: `pip freeze > requirements.lock`.
