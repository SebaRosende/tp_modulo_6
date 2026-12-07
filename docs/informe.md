# Informe breve · Asistente de preconsulta de neumonía

## 1. Problema, usuarios y alcance
Antes de una consulta, el paciente completa un formulario. El sistema valida los datos, estima la probabilidad de neumonía
con un modelo de ML y recupera antecedentes de su historial para entregar un **resumen al profesional**. Al finalizar la
revisión, un LLM redacta una nota nueva y la guarda en el historial del paciente. En la pantalla Historial, el profesional
puede pedir además un **resumen de la historia clínica completa**, que se muestra y no se guarda. **Alcance:**
demostración académica con datos sintéticos; no diagnostica ni recomienda tratamientos.

## 2. Fuentes de datos (todas sintéticas)
- **Tabular** (`data/generate_data.py`): 4000 pacientes. Primero se sortea la condición (probabilidad según edad y EPOC) y
  después se generan signos y síntomas condicionados a ella, con solapamiento entre clases y valores "No sé" (3-5 %).
  En mayores de 65 la fiebre es menos marcada (presentación atípica) para poder estudiar fairness. Prevalencia: 19 %.
- **Notas clínicas** (`data/generate_notes.py`): 19 notas de 6 pacientes. Dos pacientes con neumonía previa y notas similares
  (P001, P004) para probar que no se mezclan; tres sin antecedentes de neumonía.
- El registro de pacientes, las notas clínicas, las consultas y las revisiones se almacenan en SQLite (`data/preconsulta.sqlite3`).
  Los CSV de pacientes y notas inicializan la base; al finalizar una consulta se agrega una nota generada por LLM y vinculada
  a esa consulta. Esa nota queda disponible para el RAG de consultas posteriores. El CSV tabular de 4000 filas sigue siendo la
  fuente de entrenamiento del modelo.
- Limitación: las métricas miden qué tan bien se aprende un proceso inventado, no el desempeño clínico real.

## 3. Decisiones de implementación
- **Workflow y no agente libre**: el camino (validar → predecir → recuperar → resumir → verificar) es conocido de antemano; se
  eligió el nivel de agencia más bajo que resuelve el problema (Clase 6). El LLM redacta el resumen y, al finalizar, la nota
  clínica basada en la ficha, el clasificador, las notas recuperadas y la revisión profesional.
- **Datos obligatorios vs opcionales**: edad, sexo y signos vitales son obligatorios (sin ellos no se ejecuta el modelo).
  Los síntomas admiten "No sé": se imputan con la mediana de entrenamiento y se informan como faltantes.
- **Modelo**: RandomForest con `class_weight=balanced`, imputación dentro del `Pipeline` y split previo a todo preprocesamiento
  (sin data leakage). Baseline: regresión logística. Hiperparámetros por GridSearchCV (F1, 5 folds estratificados).
- **RAG como tool por paciente** (`recuperar_notas_paciente` en `src/rag.py`, también expuesta como tool de LangChain
  `buscar_antecedentes_neumonia`). Cada llamada: (1) trae por SQL **solo** las notas del paciente
  (`WHERE paciente_id = ?`, consulta parametrizada); (2) arma el índice sobre esas notas; (3) ejecuta la consulta fija de
  neumonía y aplica top-k y umbral de evidencia (`MIN_NOTE_SCORE`). TF-IDF por defecto (el enunciado admite "RAG o similar");
  backend opcional con embeddings multilingües (`RETRIEVER=st`). Ventajas frente a indexar toda la base en memoria: las notas
  de otros pacientes nunca salen de la base, los pesos del índice no dependen del resto de los pacientes, el costo crece con el
  historial del paciente y no con el de toda la base, y una nota recién guardada (la nota LLM al finalizar) se recupera en la
  consulta siguiente sin reconstruir nada. La consulta y los parámetros no son argumentos de la tool: un LLM que la invoque
  no puede ampliar la búsqueda.
- **Tools sobre una misma capa de datos** (`src/herramientas.py`). `database.list_notes(paciente_id)` y
  `database.get_patient(paciente_id)` (SQL parametrizado) son la única vía de acceso al historial: las usan la pantalla
  Historial y dos tools con contratos distintos. `buscar_antecedentes_neumonia` devuelve solo evidencia pertinente, ordenada
  por relevancia (la que alimenta el resumen de preconsulta y su verificador de citas). `obtener_historia_clinica` devuelve
  los datos del paciente y **todas** sus notas en orden cronológico, marcando las redactadas por el LLM en consultas
  previas. Se separaron en dos tools en lugar de una con un parámetro de modo para no debilitar la garantía de que la
  preconsulta solo cita notas recuperadas. `tools_para(paciente_id)` las crea fijadas al paciente y sin argumentos: un LLM
  que las invoque no puede pedir el historial de otro paciente, ni por error ni por un texto inyectado en una nota.
- **Resumen de la historia clínica: flujo fijo con tool y skill** (`src/historia.py`). Pasos: tool
  `obtener_historia_clinica` → skill → LLM → verificación → encabezado. Se usa un flujo fijo, y no un agente que elija tools,
  por el mismo criterio que el resto del sistema: el camino se conoce de antemano, y así es reproducible y se puede testear
  sin red. El resumen **solo se muestra** en la pantalla Historial. No se guarda en la base ni entra al RAG, para que el
  historial no acumule texto generado a partir de otro texto generado.
- **La skill define el formato** (`skills/resumen-historia-clinica/SKILL.md`). Es un archivo markdown con metadatos y
  reglas:
  - tres secciones fijas: Síntesis (hasta 50 palabras), Antecedentes respiratorios y Otros antecedentes;
  - qué cuenta como antecedente respiratorio; un síntoma mencionado como ausente no cuenta;
  - cada nota en una sola sección, en orden cronológico;
  - párrafos de hasta 60 palabras, uno por fecha, que terminan con la cita `[Nxxx]`;
  - cómo tratar las notas de consultas previas.

  El LLM del proyecto (OpenAI/Groq) no carga skills por sí mismo, así que `src/skills.py` lee el archivo y lo pasa como
  mensaje de sistema. El formato se ajusta editando el markdown, sin tocar código. Las secciones y los límites de palabras
  están en los metadatos de la skill, así que el verificador usa los mismos valores que lee el LLM.
- **Encabezado armado por código.** El título, la fecha del resumen y los datos del paciente salen de la base, con la
  plantilla `encabezado.md` de la skill. El LLM escribe solo el cuerpo, así que no puede alterar nombre, edad ni sexo.
- **Verificación antes de mostrar.** Se comprueba:
  - que las secciones estén y en orden;
  - que todas las notas del paciente estén citadas y que no haya citas de otros pacientes;
  - el orden cronológico dentro de cada sección;
  - el largo de cada párrafo;
  - que no repita título ni nombre del paciente.

  Antes se normaliza el formato: cada línea que empieza con una fecha DD/MM/AAAA es un párrafo nuevo. Si algún control
  falla, el resumen no se muestra y la pantalla indica cuál falló.
- **Resumen en tres bloques** (declarado / clasificador / antecedentes) más información faltante. La probabilidad y la clase salen
  del estado y no del LLM; `verificar` comprueba que el resumen las reproduzca, que solo cite notas recuperadas del paciente y que
  nombre los faltantes. Si un resumen del LLM falla la verificación se lo reemplaza por la plantilla.
- **Nota persistida**: solo se crea al finalizar la revisión. Requiere `LLM_API_KEY`; antes de guardarla se verifica que conserve
  probabilidad, clase, citas permitidas y datos faltantes. Si el LLM falla, la consulta permanece abierta para reintentar.

## 4. Extensiones
- **Explicabilidad (Clase 4)**: SHAP (TreeSHAP) para una predicción individual. Reparte la diferencia entre la probabilidad del
  paciente y la promedio entre las variables, de forma que **suman exactamente** esa diferencia. El resumen muestra las 4 con
  más peso, con signo (sube/baja). Si `shap` no está instalado se usa Shapley exacto por enumeración (misma propiedad aditiva).
- **Fairness (Clase 4)**: se comparan recall, tasa de falsos positivos y precisión por sexo y franja etaria sobre el test
  (`reports/fairness.md`), con `equalized_odds_difference` de fairlearn como control. Se informa y no se corrige.

## 5. Validación (`reports/resultados_eval.md`)
- **Modelo en test**: recall 0.84 · precisión 0.82 · F1 0.83 · AUC 0.97 (baseline logística: F1 0.79 · AUC 0.96).
- **Retrieval**: Recall@3, MRR y acierto exacto por paciente con `eval/retrieval_gold.json`.
- **8 casos del workflow**: típico, dato faltante, evidencia insuficiente, separación de notas por paciente, valor fuera de rango,
  respuesta "No sé", medición no disponible y error de tipeo. Cada uno registra entrada, resultado esperado, salida observada y
  validación (`eval/cases.json`); el último resultado guardado reporta 8/8 casos OK (`reports/resultados_eval.md`).
- **LLM-as-a-judge** opcional (`--judge`) con rúbrica en `eval/judge_prompt.md`; debe registrarse el modelo usado y revisar
  manualmente al menos una evaluación.
- Los chequeos automáticos de los casos son fidelidad y recuperación: ¿recuperó evidencia pertinente?, ¿el resumen se apoya
  en ella?, ¿eligió la acción correcta (pedir datos / no citar)? Con la plantilla pasan por construcción; el valor está en
  repetirlos con `--llm` y en `tests/test_verificador.py`, que prueba que el verificador rechaza un resumen con probabilidad
  inventada y una nota de otro paciente.
- **Tools y resumen de historia**:
  - `tests/test_rag.py`: la tool de recuperación consulta la base una sola vez y con el `paciente_id`, reproduce el gold set
    y ve una nota nueva sin reconstruir el índice;
  - `tests/test_historia.py`: usa un LLM simulado y comprueba que el verificador rechace cada tipo de error (nota sin
    citar, cita de otro paciente, sección faltante, orden no cronológico, párrafo largo y encabezado repetido);
  - `tests/test_app.py`: el resumen se muestra en Historial y no agrega notas a la base.

  Con el LLM real (`openai/gpt-oss-120b`, skill v2), los resúmenes de los 6 pacientes pasaron la verificación.

## 6. Hallazgos concretos
1. **Calibración del retriever.** Con una consulta genérica (tos, fiebre, disnea) y umbral 0.10, la nota de bronquitis de P002
   (sin infiltrado) puntuaba 0.32 y se recuperaba como antecedente, mientras que la internación por neumonía de P004 puntuaba 0.09
   y quedaba afuera. Reformular la consulta con términos de la condición y bajar el umbral a 0.05 llevó el acierto exacto a 6/6.
2. **Fairness.** El recall es parejo entre grupos (0.83-0.88), pero la tasa de falsos positivos sube en 65+ (0.09 frente a 0.02-0.04).
   En ese grupo la prevalencia es 0.40, y eso es parte de la explicación; con datos sintéticos no se puede inferir sesgo clínico.
3. **Modelo vs baseline.** El RandomForest mejora poco a la regresión logística (F1 0.83 vs 0.79): el problema es casi lineal por cómo se generaron los datos.
4. **Índice por paciente.** Al pasar de un índice TF-IDF global a uno armado solo con las notas del paciente, los puntajes de
   las notas pertinentes suben (N002 0.11 → 0.19, N011 0.24 → 0.28, N015 0.13 → 0.22) porque el IDF ya no se diluye con las
   notas de otros pacientes; las no pertinentes siguen en 0. El umbral 0.05 sigue separando y el acierto exacto se mantiene en
   6/6. Contracara: con 3-4 notas por paciente el IDF tiene poca información, así que el umbral debe revisarse si cambia el
   volumen de notas o el backend (con embeddings, 0.05 deja pasar casi todo).
5. **Formato del resumen de historia con un LLM real.** La primera versión de la skill fallaba en P001 por el control de
   "largo de párrafos", aunque ningún párrafo superaba las 30 palabras. `gpt-oss-120b` separaba los párrafos con un salto
   de línea simple, sin línea en blanco, y la sección entera contaba como un único párrafo de 114 palabras. Se corrigió en
   los dos lados: el código normaliza los párrafos que empiezan con fecha y la skill (v2) exige la línea en blanco. En la
   misma prueba, la nota de insuficiencia cardíaca de P004 ("sin disnea en reposo") quedaba entre los antecedentes
   respiratorios; la skill v2 aclara que un síntoma ausente no vuelve respiratoria una nota. Lección: los límites de una
   skill tienen que probarse con el modelo real, porque los tests con LLM simulado solo cubren el formato que uno
   imagina.

## 7. Limitaciones
Datos sintéticos; 19 notas (el retrieval léxico no cubre flexiones: "infiltrado" ≠ "infiltrados"); la consulta del RAG es fija
y no usa los síntomas de la consulta actual; el formulario no extrae datos de texto libre; no hay monitoreo de drift ni
calibración de probabilidades (Clase 4); la interfaz y el LLM no tienen autenticación. En el resumen de historia, el
verificador controla estructura, citas, orden y largo, pero no la fidelidad del contenido (que cada párrafo diga lo mismo
que la nota citada) ni si una nota quedó en la sección correcta. Para eso haría falta revisión humana o un LLM-as-a-judge.
La skill se probó con un solo modelo, y todas las notas del paciente entran en el prompt: con historiales largos haría
falta resumir por tramos.

## 8. Alternativa: indexación por lotes (no implementada)
Hoy el índice se arma en cada consulta. Con TF-IDF y pocas notas eso cuesta milisegundos; con embeddings, un reranker o
historiales largos, codificar las notas pasa a ser el costo dominante y conviene sacarlo del momento de la consulta:
- **Proceso programado** (p. ej. todos los días a las 6:00, antes del inicio de la atención): `cron`
  `0 6 * * * cd /app && .venv/bin/python -m src.indexar_notas`, un timer de systemd o un orquestador (Airflow, Prefect).
  Para cada paciente con notas nuevas o modificadas desde la última corrida, calcula los vectores y los guarda.
- **Almacenamiento**: una tabla `note_embeddings(nota_id, modelo, vector, indexado_en)` en la misma base (o `sqlite-vec` /
  `pgvector` si crece). En la consulta, el paso (1) sigue siendo el mismo `WHERE paciente_id = ?`, pero trae vectores ya
  calculados; solo se codifica la consulta.
- **Frescura**: una nota creada después de las 6:00 (por ejemplo, la nota LLM de una consulta finalizada a media mañana) no
  estaría indexada hasta el día siguiente. Para no perderla: indexar en el momento de guardar (en `finalize_consultation`)
  o, en la búsqueda, indexar al vuelo las notas del paciente sin vector (`indexado_en IS NULL`). El lote queda como
  reconstrucción completa y control de consistencia.
- **Versionado**: guardar el modelo con el que se calculó cada vector; si cambia el modelo de embeddings o la configuración
  del TF-IDF, el lote reindexa todo. Con TF-IDF por paciente el vocabulario depende del conjunto de notas, así que cualquier
  nota nueva invalida el índice de ese paciente: el lote tiene sentido sobre todo con embeddings, donde cada nota se
  codifica de forma independiente.
