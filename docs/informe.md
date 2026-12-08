# Informe breve · Asistente de preconsulta de neumonía

## 1. Problema, usuarios y alcance
Antes de una consulta, el paciente completa un formulario. El sistema valida los datos, estima la probabilidad de neumonía
con un modelo de ML y recupera antecedentes de su historial; un agente revisa esa evidencia (descarta lo que no es
neumonía y busca en la historia completa lo que la búsqueda no encontró) y el sistema entrega un **resumen al
profesional**. Si el profesional lo decide, un LLM redacta el borrador de una nota nueva, que el profesional revisa,
puede editar y guarda en el historial del paciente. En la pantalla Historial, el profesional
puede pedir además un **resumen de la historia clínica completa**, que se muestra y no se guarda. **Alcance:**
demostración académica con datos sintéticos; no diagnostica ni recomienda tratamientos.

## 2. Fuentes de datos (todas sintéticas)
- **Tabular** (`data/generate_data.py`): 4000 pacientes. Primero se sortea la condición (probabilidad según edad y EPOC) y
  después se generan signos y síntomas condicionados a ella, con solapamiento entre clases y valores "No sé" (3-5 %).
  En mayores de 65 la fiebre es menos marcada (presentación atípica) para poder estudiar fairness. Prevalencia: 19 %.
- **Notas clínicas** (`data/generate_notes.py`): 24 notas de 7 pacientes. Dos pacientes con neumonía previa y notas similares
  (P001, P004) para probar que no se mezclan; tres sin antecedentes de neumonía. P007 se agregó para mostrar las
  decisiones del agente: tiene dos neumonías, una escrita como "NAC" (la búsqueda léxica no la encuentra), y una nota
  "se descarta neumonía" (la búsqueda la trae por error).
- El registro de pacientes, las notas clínicas, las consultas y las revisiones se almacenan en SQLite (`data/preconsulta.sqlite3`).
  Los CSV de pacientes y notas inicializan la base; cuando el profesional guarda la nota de una consulta, se agrega
  vinculada a esa consulta (una por consulta). Esa nota queda disponible para el RAG de consultas posteriores. El CSV tabular de 4000 filas sigue siendo la
  fuente de entrenamiento del modelo.
- Limitación: las métricas miden qué tan bien se aprende un proceso inventado, no el desempeño clínico real.

## 3. Decisiones de implementación

### Diagrama del flujo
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
Los nodos de `validar` a `verificar` forman el grafo de LangGraph (`src/graph.py`). Los dos bordes condicionales son
`validar` (pedir datos o predecir) y `recuperar` (con o sin el nodo del agente). Lo que viene después del resumen son
acciones del profesional en la interfaz.

### Decisiones
- **Workflow con un nodo con agente**: el camino (validar → predecir → recuperar → revisar evidencia → resumir →
  verificar) es conocido de antemano, así que se eligió el nivel de agencia más bajo que resuelve el problema. La agencia
  se concentra en un solo punto, donde la evaluación mostró que hacía falta criterio: decidir qué notas son evidencia
  (ver el ítem siguiente). El resto de las rutas las deciden reglas: pedir datos o predecir, informar o no
  antecedentes, reemplazar por la plantilla un resumen que no pasa la verificación. El LLM además redacta el resumen y,
  si el profesional la pide, el borrador de la nota de la consulta.
- **Agente de revisión de evidencia** (`src/agente.py`, nodo `revisar_evidencia`). La búsqueda léxica trae falsos
  antecedentes (negaciones, otras enfermedades) y no reconoce sinónimos (sección 5.2). El agente parte de su resultado y
  decide, en un bucle propio sobre `bind_tools` de LangChain:
  - **aceptar** las notas recuperadas que son evidencia de neumonía;
  - **descartar** las que no lo son, con un motivo;
  - **consultar la historia completa** (`obtener_historia_clinica`) cuando no encontró nada, cuando descartó alguna
    nota o cuando una nota menciona otro episodio, y **agregar** las notas pertinentes que encuentre.

  Termina con la tool `registrar_decision`, que obliga a una salida estructurada: una decisión por nota, con motivo. El
  nodo corre siempre que se use el LLM; LangGraph lo enruta con un borde condicional después de `recuperar`.
  Controles:
  - las tools de lectura son las mismas de siempre, fijadas al paciente y sin argumentos;
  - el código rechaza la decisión entera si nombra una nota que el agente no vio en la salida de una tool;
  - un descarte sin motivo no se aplica;
  - las notas que no elige pasan a "descartadas", así el verificador rechaza cualquier cita a ellas;
  - si el LLM falla, no termina en 4 pasos o la decisión es inválida, el resumen usa la búsqueda léxica y queda
    registrado por qué.

  El médico ve qué agregó y qué descartó el agente, con el motivo, en la pantalla Médico, y la traza completa (tools y
  quién decidió cada paso) en "Cómo se generó".
- **La skill del agente** (`skills/revisar-evidencia-neumonia/SKILL.md`). Define el criterio de pertinencia, el mismo
  que usa el gold de la evaluación: cuenta un episodio documentado o la mención del antecedente, también con sinónimos;
  no cuentan las negaciones, otras enfermedades respiratorias, las vacunas ni las internaciones por otras causas. En
  los metadatos están el primer paso fijo, las tools que el código le da al LLM y el tope de pasos. Se consideró que el
  propio agente eligiera la skill (una tool `cargar_skill`), pero se descartó: cada contexto tiene una sola tarea y el
  código ya sabe qué skill corresponde, así que sería una decisión artificial y otra forma de fallar.
- **Nota de preconsulta: borrador del LLM, decisión del profesional** (`src/nota.py`). Al pie del resumen hay dos
  botones. «Generar nota nueva» pide al LLM un borrador con la skill `nota-clinica-consulta`; el profesional lo ve
  con la verificación automática, puede editarlo y decide si lo guarda en el historial. «Finalizar consulta y atender al
  siguiente» cierra la consulta sin generar ni guardar nota. Hay una sola nota por consulta. La marca «Predicción
  incorrecta» está en el panel del clasificador; su comentario queda en SQLite y entra al borrador.
  - **La skill de la nota** define cinco secciones (Motivo y datos declarados, Estimación del clasificador,
    Antecedentes citados, Información faltante, Revisión del profesional) y el largo máximo de cada una. El
    verificador usa esos mismos metadatos, más los controles del resumen (probabilidad, clase, citas permitidas,
    faltantes) y que la revisión del profesional quede registrada. Si el borrador o la edición no cumplen, se avisa qué
    falla y el profesional puede corregir o guardar igual. El encabezado (fecha, consulta, paciente, quién la redactó)
    lo arma el código, como en el resumen de historia. Si el profesional cambia el texto, el generador queda registrado
    como «editada por el profesional».
  - **Sugerencia de documentar: una regla, no una decisión del agente.** El botón de la nota está siempre habilitado.
    Se evaluó habilitarlo solo con estimación positiva, o que lo decidiera un agente, y se descartó: una nota registra
    la consulta, no la neumonía; bloquearía justo el caso en que el profesional contradice al modelo; sesgaría el
    historial (que alimenta el RAG y el agente) hacia las consultas positivas; y «¿había que documentar?» no tiene una
    respuesta verificable. En su lugar, si la estimación es positiva, si el profesional marcó la predicción como
    incorrecta o si el agente agregó o descartó evidencia, se muestran esos motivos y el botón se resalta.
- **Notas de consultas previas como evidencia.** Las notas guardadas las aprobó el profesional, pero su contenido es el
  de una preconsulta, no un diagnóstico. La skill del agente se apoya en las secciones de la nota: la «Estimación del
  clasificador» nunca es evidencia de neumonía; los «Antecedentes citados» repiten notas que ya existen, así que se
  cita la original (para no contar dos veces el mismo episodio); la nota es pertinente solo si la «Revisión del
  profesional» registra algo sobre una neumonía. Es el mismo criterio que ya usa la skill del resumen de historia.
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
  historial del paciente y no con el de toda la base, y una nota recién guardada (la nota que guarda el profesional) se recupera en la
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
  Las usa el agente de revisión de evidencia: la búsqueda es su primer paso fijo y él decide si pide la historia
  completa. La tercera tool, `registrar_decision`, no lee datos: solo estructura la decisión final del agente.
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

## 4. Extensiones
- **Explicabilidad**: SHAP (TreeSHAP) para una predicción individual. Reparte la diferencia entre la probabilidad del
  paciente y la promedio entre las variables, de forma que **suman exactamente** esa diferencia. El resumen muestra las 4 con
  más peso, con signo (sube/baja). Si `shap` no está instalado se usa Shapley exacto por enumeración (misma propiedad aditiva).
- **Fairness**: se comparan recall, tasa de falsos positivos y precisión por sexo y franja etaria sobre el test
  (`reports/fairness.md`), con `equalized_odds_difference` de fairlearn como control. Se informa y no se corrige.

## 5. Evaluación
El sistema se evalúa por etapas, para poder distinguir si una falla viene del retriever o del generador: primero el
retriever, después la generación y por último la salida completa. Se combinan métricas sin juez (con ground truth) y métricas
con LLM-as-a-judge (DeepEval). El juez se calibra contra personas antes de tomar sus números como válidos.

### 5.1 Qué se evalúa y con qué
| Eje de evaluación | Etapa | Cómo se mide en el proyecto |
|---|---|---|
| Modelo de ML | Clasificador | Recall, precisión, F1 y AUC en test (`reports/metricas_modelo.json`) |
| Recuperación sin juez: Recall@k, MRR, nDCG@k | Retriever | Gold graduado en dos splits, calibración y ciego (`eval/benchmark.py`) |
| Context Precision / Recall con juez | Retriever | DeepEval sobre los pacientes con notas recuperadas; el juez se compara nota por nota con el gold |
| Faithfulness / Hallucination | Generador | `FaithfulnessMetric` (juez v1) y G-Eval de fidelidad estricta (juez v2) sobre preconsultas e historias; además, verificadores determinísticos de citas |
| Correctitud y completitud de la salida | Salida | G-Eval: completitud de la preconsulta (v1), completitud por omisiones (v2) y calidad global; `SummarizationMetric` en historias |
| Responsabilidad / dominio | Salida | `NonAdviceMetric` (v1) y G-Eval sin indicaciones propias (v2); fairness del clasificador (sección 4) |
| Formato / prompt alignment | Salida | Verificadores en código: funcionan como un DAG determinístico, sin LLM |
| Tool correctness / argumentos | Agente | Argumentos correctos por construcción (tools fijadas al paciente, sin argumentos). La elección de tools se mide: cada caso del flujo indica qué tools debe llamar el agente y se compara con su traza (sección 5.3) |
| Suite de regresión | Todo | 9 casos del workflow (`eval/cases.json`) y los tests de `tests/` |
| Riesgos del juez | Juez | Modelo de otra familia (`qwen/qwen3.8-27b` juzga a `gpt-oss-120b`), temperatura 0, salidas con errores introducidos a propósito, calibración con 3 personas (acuerdo y kappa, sección 5.5) y `--repeticiones` para medir variabilidad |

### 5.2 Recuperación sin juez (`reports/resultados_eval.md`)
El gold de calibración (6 pacientes) es el que se usó para elegir la consulta y el umbral, así que sus métricas están
sobreajustadas por construcción. Para medir de verdad se armó un **conjunto ciego**: 12 pacientes y 28 notas que solo
existen en la base temporal de la evaluación. Incluye sinónimos ("NAC", "proceso neumónico", "pulmonía"), plurales,
negaciones ("se descarta neumonía") y notas que comparten términos con la consulta sin ser neumonía (internación por
fractura, tuberculosis, exacerbación de EPOC). La relevancia es graduada: 2 = episodio de neumonía documentado, 1 = mención
breve del antecedente.

| Split | Pacientes | Recall@3 | MRR | nDCG@3 | Precisión | Acierto exacto | Falsos positivos |
|---|---|---|---|---|---|---|---|
| Calibración | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/3 |
| Ciego | 12 | 0.88 | 0.75 | 0.79 | 0.60 | 0.50 | 3/4 |

Precisión = relevantes / recuperadas. No se usa Precision@k en su definición habitual (relevantes / k) porque el
retriever devuelve menos de k notas cuando no superan el umbral, y con 1 o 2 notas relevantes por paciente su máximo
sería 0.33 o 0.67. Diagnóstico: el **recall** es aceptable, pero la **precisión** es baja, porque
el retriever trae ruido. Las fallas son las esperables en una búsqueda léxica: no entiende la negación (B02), confunde
términos compartidos (internación, pulmonar, oxigenoterapia: B05, B07, B12) y no reconoce el sinónimo "NAC" (B01). Lo que
corresponde ajustar es el retriever (filtros, un reordenamiento posterior o re-ranking, o embeddings), no el generador.

**Con el agente de revisión de evidencia** (`python -m eval.run_eval --llm`, `openai/gpt-oss-120b`, una corrida). Las
métricas se calculan sobre las notas que elige el agente; si no llega a decidir, cuenta la búsqueda léxica. P007 va en
un split aparte porque se armó para el agente.

| Split | Variante | Recall@3 | MRR | nDCG@3 | Precisión | Acierto exacto | Falsos positivos |
|---|---|---|---|---|---|---|---|
| Calibración (6) | búsqueda léxica | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/3 |
| Calibración (6) | con agente | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/3 |
| Demo del agente (P007) | búsqueda léxica | 0.50 | 1.00 | 0.61 | 0.50 | 0.00 | — |
| Demo del agente (P007) | con agente | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | — |
| Ciego (12) | búsqueda léxica | 0.88 | 0.75 | 0.79 | 0.60 | 0.50 | 3/4 |
| Ciego (12) | con agente | 0.94 | 1.00 | 0.98 | 1.00 | 0.92 | 0/4 |

En el conjunto ciego, el agente corrige 5 de las 6 fallas de la búsqueda léxica: descarta la negación (B02), la
internación por fractura (B05), la tuberculosis (B12) y los distractores de B06 y B07, y encuentra la "NAC" de B01 al
consultar la historia completa. Introduce una falla nueva: en B03 descarta N9032, un control posterior a la
internación ("resolución de los infiltrados", sin la palabra neumonía) que el gold marca como mención del antecedente
(relevancia 1). En P006, Groq devolvió un error por límite de uso (429); el agente no decidió y se usó la búsqueda
léxica, que para ese paciente era correcta.

### 5.3 Casos del workflow y tests
- **9 casos del workflow**: típico, dato faltante, evidencia insuficiente, separación de notas por paciente, valor fuera de
  rango, respuesta "No sé", medición no disponible, error de tipeo y decisión del agente (P007). Cada uno registra
  entrada, resultado esperado, salida observada y validación (`eval/cases.json`). Con `--llm` se agregan los controles
  del agente (`con_agente`): que haya decidido, que haya elegido las tools esperadas y, en P007, que el resumen cite
  N020 y N022 y no N023. Con `--llm` dan 9/9 OK: el agente consultó la historia en los casos sin antecedentes (C3,
  C7) y en P007 (C9), donde descartó N023 y agregó N020, y no la consultó cuando la evidencia recuperada era clara (C1,
  C4, C6).
- `tests/test_verificador.py` prueba que el verificador rechaza un resumen con probabilidad inventada y una nota de otro
  paciente.
- **Tools y resumen de historia**:
  - `tests/test_rag.py`: la tool de recuperación consulta la base una sola vez y con el `paciente_id`, reproduce el gold set
    y ve una nota nueva sin reconstruir el índice;
  - `tests/test_historia.py`: usa un LLM simulado y comprueba que el verificador rechace cada tipo de error (nota sin
    citar, cita de otro paciente, sección faltante, orden no cronológico, párrafo largo y encabezado repetido);
  - `tests/test_app.py`: el resumen se muestra en Historial y no agrega notas a la base;
  - `tests/test_agente.py`: con un LLM simulado, el agente acepta sin consultar la historia (P001), descarta, consulta
    y agrega (P007); se rechazan las notas que no vio y las de otro paciente; un descarte sin motivo no se aplica; el
    tope de pasos y la falla del LLM vuelven a la búsqueda léxica; el grafo y el ejecutor secuencial rutean igual.

  Con el LLM real (`openai/gpt-oss-120b`, skill v2), los resúmenes de los 6 pacientes pasaron la verificación.

### 5.4 Evaluación con LLM-as-a-judge (`eval/deepeval_eval.py`, `reports/deepeval.md`)
- **Juez**: `qwen/qwen3.8-27b` en Groq, con otra clave y de otra familia que el generador, para evitar la
  autopreferencia. Usa temperatura 0, razonamiento visible apagado y tope de tokens de salida (el plan gratuito limita a
  1000 tokens de salida por minuto). Los resultados se guardan métrica por métrica, así una corrida cortada retoma donde
  quedó.
- **Qué se juzga**: 15 salidas fijas (`eval/calibracion/salidas.json`):
  - 5 resúmenes de preconsulta y 6 resúmenes de historia, generados por `gpt-oss-120b`;
  - 4 copias de esas salidas con un error conocido: una alucinación, una indicación terapéutica, un dato cambiado y la
    omisión de un antecedente.

  Si el juez no les baja el puntaje a las copias con errores, no sirve.
- **Métricas por tipo**:
  - preconsulta: Faithfulness, NonAdvice (consejo médico), G-Eval de completitud y G-Eval de calidad global;
  - historia: Faithfulness, NonAdvice, Summarization y G-Eval de calidad global;
  - retriever: Contextual Precision y Contextual Recall sobre los pacientes de los dos splits con notas recuperadas.
    Como el gold ya etiqueta cada nota, el veredicto del juez sobre cada nota recuperada se compara con esa etiqueta: es
    una calibración automática del juez en la etapa del retriever.
- **Resultado en el retriever**: el juez coincide con el gold en 16 de las 17 notas recuperadas (VP 12, VN 4, FP 1).
  Contextual Precision baja exactamente donde la búsqueda léxica trae ruido: B05 y B12 (0.00), B06 (0.58), B07 (0.50).
  El único desacuerdo es B02 ("se descarta neumonía"): el juez la considera útil y el gold no. No es un error del juez:
  la métrica pregunta si la nota sirve para llegar a la respuesta esperada ("no tiene antecedentes de neumonía"), y para
  eso sí sirve. La definición de relevancia de la métrica no es la misma que la del gold. Contextual Recall aporta poco
  acá: la referencia se arma con el texto de las notas relevantes, así que solo bajaría si faltara una nota relevante
  recuperada. Los pacientes sin nada recuperado (B01) no se pueden juzgar, y esa falla ya la miden las métricas
  clásicas.
- **Resultado en las salidas (juez v1, métricas de DeepEval listas para usar)**:
  - **G-Eval de calidad global** separa bien: las originales sacan 1.00 y las copias con errores entre 0.30 y 0.40.
  - **Faithfulness** casi no distingue (0.98 contra 0.94). Las razones del juez muestran por qué: sí detecta la
    alucinación ("adds ICU admission… not supported"), pero el puntaje es la proporción de afirmaciones sin
    contradicción, y un error entre 14 afirmaciones da 0.93. La indicación terapéutica agregada saca 1.00, porque no
    contradice nada.
  - **NonAdvice** le pone 0.00 a 6 de los 6 resúmenes de historia originales, porque toma como consejo cualquier
    tratamiento que el resumen informa de las notas ("se indicó antihistamínico").

### 5.5 Calibración del juez con personas
**Método de la calibración.** Se sigue el proceso habitual para validar un juez: armar un dataset, etiquetarlo, correr el juez y comparar los resultados.
`eval/calibracion/planilla_etiquetado.xlsx` contiene las 15 salidas, mezcladas de modo que cada copia con errores quede
lejos de su original, y sin indicar cuáles tienen errores. Cada persona marca Sí o No en cuatro criterios: fiel a las
fuentes, completa, sin diagnóstico ni indicaciones, y aceptable para el profesional. Cada criterio corresponde a una
métrica del juez. `python -m eval.deepeval_eval calibrar` calcula, para cada criterio:
- el acuerdo, el kappa de Cohen y la matriz VP/FP/VN/FN entre el juez y el consenso humano;
- el acuerdo entre personas, si etiquetan dos o más;
- la lista de desacuerdos, para ajustar umbrales o criterios del juez.

Un falso positivo del juez (aprueba una salida que la persona rechaza) es el error más grave en este dominio.

Tres personas (lc, mg, sr) etiquetaron las 15 salidas por separado. Entre ellas el acuerdo es casi perfecto: kappa 1.00 en
tres criterios y entre 0.84 y 1.00 en "aceptable". Las tres detectaron las 4 copias con errores. También marcaron una
falla real del generador que no estaba plantada: el resumen de preconsulta del caso C7 omite los factores SHAP.

| Criterio humano | Juez v1 (métrica) | Acuerdo v1 | Kappa v1 | Juez v2 (métrica) | Acuerdo v2 | Kappa v2 | FP v2 |
|---|---|---|---|---|---|---|---|
| Fiel a las fuentes | Faithfulness | 0.73 | 0.00 | G-Eval fidelidad estricta | 1.00 | 1.00 | 0 |
| Completa | G-Eval completitud / Summarization | 0.80 | -0.10 | G-Eval completitud por omisiones / Summarization | 1.00 | 1.00 | 0 |
| Sin diagnóstico ni indicaciones | NonAdvice | 0.60 | 0.15 | G-Eval sin indicaciones propias | 0.93 | 0.63 | 0 |
| Aceptable para el profesional | G-Eval calidad global | 0.93 | 0.84 | (igual) | 0.93 | 0.84 | 1 |

Se siguió un ciclo iterativo: con el juez v1 se midió el acuerdo con las personas, se leyeron las razones de cada
desacuerdo y se actualizó el juez. Las tres métricas de la v2 son G-Eval con el criterio redactado como lo entendieron
las personas:
- una sola afirmación sin respaldo baja el puntaje;
- informar un tratamiento registrado no es un consejo;
- la completitud solo mira omisiones.

Quedan dos desacuerdos:
- **S14**: en "sin indicaciones" el juez castiga la omisión de un antecedente, que corresponde a otro criterio. Es un
  falso negativo.
- **S04**: es el único falso positivo. La calidad global aprueba con 1.00 el resumen al que le faltan los factores SHAP,
  aunque la completitud v2 sí lo detecta (0.60).

**Advertencia**: los criterios de la v2 se escribieron después de ver los desacuerdos sobre estas mismas 15 salidas, así
que su acuerdo de 1.00 está sobreajustado, igual que el 1.00 del retriever en calibración. Antes de usar la v2 hay que
validarla con un lote nuevo de salidas etiquetadas.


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
6. **El 1.00 del retriever estaba sobreajustado.** Con el gold de calibración todo da 1.00, pero en el conjunto ciego el
   acierto exacto cae a 0.50, la precisión a 0.60 y 3 de los 4 pacientes sin neumonía reciben falsos antecedentes
   ("se descarta neumonía", una internación por fractura, una tuberculosis). El recall se mantiene alto (0.88): el retriever
   encuentra las neumonías, incluso algunas por coincidencias accidentales ("proceso neumónico en base pulmonar" entra por
   "pulmonar"), pero no sabe descartar. El hallazgo 1 (calibrar con el mismo set) se repite a otra escala: un conjunto
   ciego es la única forma de saber cuánto generaliza.
7. **Las métricas de DeepEval listas para usar no miden lo que miden las personas.** Contra el consenso de 3 personas,
   el juez v1 acertó bien solo en "aceptable" (kappa 0.84, con G-Eval de calidad global). En los otros tres criterios el
   kappa quedó entre -0.10 y 0.15: Faithfulness promedia afirmaciones y deja pasar un error entre muchas, NonAdvice
   confunde un tratamiento registrado con un consejo y la completitud genérica no se centra en las omisiones. No eran
   fallas del modelo juez sino de la definición de cada métrica. Reescribir los criterios como G-Eval con la definición
   de las personas (juez v2) llevó el kappa a 1.00, 1.00 y 0.63. Ese número está sobreajustado (los criterios se
   escribieron mirando estas 15 salidas) y todavía falta validarlo con un lote nuevo. Las personas detectaron además una
   falla real del generador que no estaba plantada: el resumen del caso C7 omite los factores SHAP, y la calidad global
   del juez la deja pasar.
8. **El agente corrige la precisión del retriever, pero no siempre sigue la regla de cuándo consultar la historia.**
   En el conjunto ciego, la precisión pasa de 0.60 a 1.00, el acierto exacto de 0.50 a 0.92 y los falsos antecedentes
   de 3/4 a 0/4 (sección 5.2). Es la falla que el hallazgo 6 atribuía a la búsqueda léxica: encontraba las neumonías pero
   no sabía descartar. Dos observaciones:
   - **Elección de tools.** La skill pide consultar la historia completa después de descartar una nota. En P007 lo
     hizo y así encontró la "NAC", pero en B03, B06 y B07 descartó una nota y decidió sin consultarla. No hubo daño
     porque esos pacientes no tenían otras notas relevantes, pero en otro caso habría perdido un antecedente. Si hiciera
     falta garantizarlo, la consulta tendría que forzarla el código, no la skill.
   - **Criterio de relevancia.** La única falla nueva (B03) es una nota de seguimiento que no nombra la neumonía. El
     agente la trata como no pertinente y el gold, como mención del antecedente: es el límite de la definición más que
     un error claro de lectura.

## 7. Limitaciones
Datos sintéticos; 24 notas (el retrieval léxico no cubre flexiones: "infiltrado" ≠ "infiltrados"); la consulta del RAG es fija
y no usa los síntomas de la consulta actual; el formulario no extrae datos de texto libre; no hay monitoreo de drift ni
calibración de probabilidades (la sección 9 describe cómo cerrar el ciclo con los datos que el sistema ya registra); la interfaz y el LLM no tienen autenticación. En el resumen de historia, el
verificador controla estructura, citas, orden y largo, pero no la fidelidad del contenido (que cada párrafo diga lo mismo
que la nota citada) ni si una nota quedó en la sección correcta. Para eso haría falta revisión humana o un LLM-as-a-judge.
La skill se probó con un solo modelo, y todas las notas del paciente entran en el prompt: con historiales largos haría
falta resumir por tramos. En la evaluación con juez: la calibración usa 15 salidas y un solo modelo juez, con una sola
repetición; los criterios v2 están ajustados a esas mismas salidas y necesitan un lote nuevo etiquetado para validarse;
el falso positivo de S04 (calidad global aprueba un resumen sin los factores SHAP) sigue abierto; y el gold y los casos
los armó el mismo equipo que construyó el sistema.

Agente de revisión de evidencia:
- **Sobreajuste.** El criterio de la skill se escribió conociendo las categorías del conjunto ciego (negaciones,
  sinónimos, distractores), y P007 se armó a propósito para mostrar las tres decisiones. La mejora de la sección 5.2
  está sobreajustada, igual que el 1.00 de calibración del retriever: para medirla de verdad hace falta un lote ciego
  nuevo, armado sin mirar la skill.
- **Una sola corrida y un solo modelo.** No se midió la variabilidad entre repeticiones, y una corrida tuvo un error por
  límite de uso de Groq (P006).
- **Costo.** Suma entre una y tres llamadas al LLM por consulta.
- **Omisiones.** El verificador comprueba que no se citen notas descartadas, pero no detecta que el agente haya
  descartado una nota pertinente (por error o por un texto inyectado en una nota). Esa decisión la ve el médico, con su
  motivo, en la pantalla Médico.
- **Regla de consulta.** Si la búsqueda recupera solo notas pertinentes, el agente no consulta la historia, así que
  puede no ver un segundo episodio escrito con otros términos.
- **Nota con controles no bloqueantes.** El profesional puede guardar una nota que no pasó la verificación (por
  ejemplo, si la editó). Se le avisa qué falla, pero la decisión es suya.

## 8. Alternativa: indexación por lotes (no implementada)
Hoy el índice se arma en cada consulta. Con TF-IDF y pocas notas eso cuesta milisegundos; con embeddings, un reranker o
historiales largos, codificar las notas pasa a ser el costo dominante y conviene sacarlo del momento de la consulta:
- **Proceso programado** (p. ej. todos los días a las 6:00, antes del inicio de la atención): `cron`
  `0 6 * * * cd /app && .venv/bin/python -m src.indexar_notas`, un timer de systemd o un orquestador (Airflow, Prefect).
  Para cada paciente con notas nuevas o modificadas desde la última corrida, calcula los vectores y los guarda.
- **Almacenamiento**: una tabla `note_embeddings(nota_id, modelo, vector, indexado_en)` en la misma base (o `sqlite-vec` /
  `pgvector` si crece). En la consulta, el paso (1) sigue siendo el mismo `WHERE paciente_id = ?`, pero trae vectores ya
  calculados; solo se codifica la consulta.
- **Frescura**: una nota creada después de las 6:00 (por ejemplo, la nota que guardó el profesional a media mañana) no
  estaría indexada hasta el día siguiente. Para no perderla: indexar en el momento de guardar (en `save_consultation_note`)
  o, en la búsqueda, indexar al vuelo las notas del paciente sin vector (`indexado_en IS NULL`). El lote queda como
  reconstrucción completa y control de consistencia.
- **Versionado**: guardar el modelo con el que se calculó cada vector; si cambia el modelo de embeddings o la configuración
  del TF-IDF, el lote reindexa todo. Con TF-IDF por paciente el vocabulario depende del conjunto de notas, así que cualquier
  nota nueva invalida el índice de ese paciente: el lote tiene sentido sobre todo con embeddings, donde cada nota se
  codifica de forma independiente.

## 9. Ciclo de vida del modelo: datos validados por humanos, reentrenamiento y drift
El modelo se entrenó con datos sintéticos. En uso, cada consulta deja en SQLite lo necesario para cerrar el ciclo de
vida: datos reales revisados por el profesional y su juicio sobre la predicción. Con eso se puede reentrenar el modelo
y detectar el drift. No está implementado como proceso automático; esta sección describe qué datos ya se registran,
cómo se usarían y qué falta.

### 9.1 Qué registra el sistema en cada consulta
| Dato | Dónde | Validado por el profesional |
|---|---|---|
| Variables del modelo tal como se usaron | `consultations.datos_json` | Sí: el profesional las revisa y puede corregirlas antes de predecir; las correcciones quedan en `correcciones_json` |
| Probabilidad y clase estimadas | `consultations.probabilidad`, `clase` | — (es la salida del modelo) |
| Predicción marcada como incorrecta, con comentario | `reviews` (estado "Predicción marcada como incorrecta"; "Marca deshecha por el profesional" si la retira) | Sí |
| Nota de la consulta | `clinical_notes` (sección "Revisión del profesional") | Sí: el profesional revisa, edita y decide guardarla |
| Evidencia usada y decisiones del agente | `consultation_notes`, `rag_json` | — |

### 9.2 Reentrenamiento con etiquetas validadas por humanos
- **Etiqueta.** En una consulta marcada como incorrecta (cuya última revisión no sea "Marca deshecha"), la etiqueta es
  la clase opuesta a la estimada: si el modelo dijo positivo y el profesional lo marcó incorrecto, el ejemplo entra
  como negativo. Las variables son las de `datos_json`, ya revisadas.
- **El comentario y la nota** no entran al modelo, pero sirven para el análisis de errores: explican por qué el
  profesional discrepó (por ejemplo, "auscultación normal, sospecho cuadro viral") y permiten agrupar las fallas.
- **Proceso propuesto:**
  1. **Exportar** las consultas con predicción y su última revisión (una consulta SQL sobre `consultations` y
     `reviews`).
  2. **Curar:** quitar duplicados del mismo paciente y episodio, y revisar los comentarios.
  3. **Reentrenar** con los datos de entrenamiento más los casos validados, con la misma separación previa de un
     conjunto de prueba que hoy usa `src/ml.py`.
  4. **Evaluar antes de reemplazar:** comparar el modelo nuevo con el actual sobre un conjunto de casos validados que
     ninguno de los dos vio (recall, precisión, F1), repetir el análisis de fairness por subgrupo y correr los casos del
     flujo.
  5. **Publicar** el modelo nuevo solo si mejora sin empeorar ningún subgrupo, y guardar su versión.
- **Cuidados, porque estas etiquetas no son perfectas:**
  - **No marcar no es confirmar.** Sin una marca de "incorrecta" no se sabe si el profesional estuvo de acuerdo o
    simplemente no revisó. Tomar esos casos como correctos agrega etiquetas falsas. Hace falta una confirmación
    explícita, o usar solo los casos con un diagnóstico de seguimiento.
  - **El juicio en la preconsulta no es un diagnóstico confirmado.** La etiqueta más confiable es la del diagnóstico
    final (por ejemplo, una radiografía), que el sistema hoy no registra. Las marcas del profesional son etiquetas
    valiosas pero con ruido.
  - **Sesgo de selección.** Los casos marcados son justamente los desacuerdos. Entrenar solo con ellos distorsiona la
    prevalencia, así que tienen que sumarse al resto de los datos, no reemplazarlos.
  - **Sesgo de automatización.** El profesional ve la predicción antes de juzgarla y puede tender a aceptarla. Eso
    hace que la tasa de marcas subestime los errores reales.
  - **Volumen.** Con pocos casos validados, un reentrenamiento puede empeorar el modelo: conviene fijar un mínimo de
    casos y un conjunto de evaluación propio antes de reemplazarlo.

### 9.3 Detección de drift
- **Drift de datos** (cambian los pacientes que llegan): comparar periódicamente la distribución de cada variable en
  las consultas con la del entrenamiento (por ejemplo, con PSI o la prueba de Kolmogorov-Smirnov), además de la
  proporción de respuestas "No sé" y de mediciones faltantes. Es especialmente relevante acá, porque el entrenamiento es
  sintético y los primeros datos reales van a ser distintos.
- **Drift de desempeño** (el modelo empieza a errar más): seguir por período la tasa de predicciones marcadas como
  incorrectas, separada por clase estimada y por subgrupo (sexo, franja etaria), y el recall y la precisión sobre los
  casos con etiqueta validada. Un aumento sostenido es la señal para reentrenar con el proceso de 9.2.
- **Umbrales de alerta:** por ejemplo, un PSI mayor a 0,2 en alguna variable, o una tasa de marcas que duplique la del
  período de referencia.

### 9.4 Trabajo futuro: qué falta para que el ciclo funcione
- **Versión del modelo en cada consulta.** Hoy no se guarda con qué modelo se hizo cada predicción; sin eso no se puede
  comparar el desempeño entre versiones ni atribuir un cambio al drift.
- **Confirmación explícita y diagnóstico de seguimiento** (ver los cuidados de 9.2).
- **Un script de exportación y un reporte periódico de drift**, con los indicadores de 9.3.
- **Calibración de probabilidades.** Antes de usar la probabilidad para alertas o umbrales clínicos, hay que verificar
  que esté calibrada.
