# Informe breve · Asistente de preconsulta de neumonía

## 1. Problema, usuarios y alcance
Antes de una consulta, el paciente completa un formulario. El sistema valida los datos, estima la probabilidad de neumonía
con un modelo de ML y recupera antecedentes de su historial; un agente revisa esa evidencia (descarta lo que no es
neumonía y busca en la historia completa lo que la búsqueda no encontró) y el sistema entrega un **resumen al
profesional**. Si el profesional lo decide, un LLM redacta el borrador de una nota que el profesional revisa, puede
editar y guarda en el historial.

- **Usuarios:** el **paciente**, que carga sus datos (formulario o chat guiado) y no ve resultados; y el **profesional**,
  que revisa los datos antes de predecir, lee el resumen con la evidencia, marca si la predicción le parece incorrecta y
  decide si documenta la consulta.
- **Alcance:** demostración académica con datos sintéticos; no diagnostica ni recomienda tratamientos.

## 2. Fuentes de datos (todas sintéticas)
- **Tabular** (`data/generate_data.py`): 4000 pacientes. Primero se sortea la condición (probabilidad según edad y EPOC) y
  después se generan signos y síntomas condicionados a ella, con solapamiento entre clases y valores "No sé" (3-5 %).
  En mayores de 65 la fiebre es menos marcada (presentación atípica) para poder estudiar fairness. Prevalencia: 19 %.
- **Notas clínicas** (`data/generate_notes.py`): 24 notas de 7 pacientes, con identificador y fecha. Dos pacientes con
  neumonía previa y notas similares (P001, P004) para probar que no se mezclan; tres sin antecedentes de neumonía. P007
  muestra las decisiones del agente: una neumonía escrita como "NAC" (la búsqueda léxica no la encuentra) y una nota
  "se descarta neumonía" (la búsqueda la trae por error).
- **Persistencia:** pacientes, notas, consultas, revisiones y notas guardadas en SQLite (`data/preconsulta.sqlite3`).
  Los CSV inicializan la base; la nota que guarda el profesional queda vinculada a su consulta y disponible para el RAG
  de consultas posteriores. El CSV tabular es la fuente de entrenamiento del modelo.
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
Los nodos de `validar` a `verificar` forman el grafo de LangGraph (`src/graph.py`), con dos bordes condicionales:
`validar` (pedir datos o predecir) y `recuperar` (con o sin el agente). Lo que sigue al resumen son acciones del
profesional en la interfaz.

### Decisiones
- **Workflow con un solo nodo agéntico.** El camino es conocido de antemano, así que se eligió el nivel de agencia más
  bajo que resuelve el problema. La agencia se concentra donde la evaluación mostró que hacía falta criterio: decidir
  qué notas son evidencia (sección 5.2). El resto de las rutas las deciden reglas: pedir datos o predecir, informar o no
  antecedentes, reemplazar por la plantilla un resumen que no pasa la verificación.
- **Datos y modelo.** Edad, sexo y signos vitales son obligatorios (sin ellos no se ejecuta el modelo); los síntomas
  admiten "No sé", se imputan con la mediana de entrenamiento y se informan como faltantes. RandomForest con
  `class_weight=balanced`, imputación dentro del `Pipeline` y split previo a todo preprocesamiento (sin data leakage);
  hiperparámetros por GridSearchCV (F1, 5 folds estratificados); baseline: regresión logística.
- **RAG por paciente** (`src/rag.py`). Cada búsqueda trae por SQL parametrizado **solo** las notas del paciente
  (`WHERE paciente_id = ?`), arma el índice TF-IDF sobre ellas y aplica una consulta fija de neumonía, top-k 3 y un umbral
  de evidencia (`MIN_NOTE_SCORE` 0.05); si nada lo supera, el resumen informa que no hay antecedentes relevantes.
  Backend opcional con embeddings (`RETRIEVER=st`). Así las notas de otros pacientes no salen de la base, los pesos no
  dependen del resto de la base y una nota recién guardada se recupera en la consulta siguiente sin reconstruir nada.
- **Tools fijadas al paciente** (`src/herramientas.py`), sobre la misma capa de datos que usa la interfaz:
  - `buscar_antecedentes_neumonia`: la búsqueda del RAG; devuelve solo evidencia, ordenada por relevancia;
  - `obtener_historia_clinica`: los datos del paciente y **todas** sus notas en orden cronológico;
  - `registrar_decision`: no lee datos; estructura la decisión final del agente (una decisión por nota, con motivo).

  Las de lectura se crean para un paciente y **no tienen argumentos**: un LLM no puede pedir otro historial ni ampliar la
  búsqueda, ni por error ni por un texto inyectado en una nota. Son dos tools y no una con modo para no debilitar la
  garantía de que el resumen solo cita notas recuperadas.
- **Agente de revisión de evidencia** (`src/agente.py`, nodo `revisar_evidencia`, skill
  `skills/revisar-evidencia-neumonia/`). Corre siempre que se use el LLM, en un bucle propio sobre `bind_tools` de
  LangChain. Su primer paso fijo es la búsqueda; después decide:
  - **aceptar** las notas recuperadas que son evidencia de neumonía;
  - **descartar** las que no lo son, con un motivo;
  - **consultar la historia completa** cuando no encontró nada, descartó alguna nota o una nota menciona otro episodio,
    y **agregar** lo pertinente.

  La skill define el criterio de pertinencia (el mismo del gold de la evaluación: cuentan los episodios y las menciones
  del antecedente, también con sinónimos; no las negaciones, otras enfermedades, vacunas ni internaciones por otras
  causas), las tools que se le dan y el tope de 4 pasos. Controles en código: se rechaza la decisión entera si nombra una
  nota que el agente no vio; un descarte sin motivo no se aplica; las notas no elegidas pasan a "descartadas", así que
  el verificador rechaza citarlas; si el LLM falla o no termina, el resumen usa la búsqueda léxica y queda registrado
  por qué. El médico ve qué agregó o descartó el agente, con el motivo, y la traza completa en "Cómo se generó". Se
  descartó que el agente eligiera la skill: cada contexto tiene una sola tarea y sería otra forma de fallar.
- **Resumen en tres bloques verificado.** Declarado / clasificador / antecedentes, más información faltante. La
  probabilidad y la clase salen del estado, no del LLM; `verificar` comprueba que el resumen las reproduzca, que solo cite
  notas recuperadas del paciente y que nombre los faltantes. Si un resumen del LLM falla, se reemplaza por la plantilla.
- **Nota de preconsulta: borrador del LLM, decisión del profesional** (`src/nota.py`, skill
  `skills/nota-clinica-consulta/`). «Generar nota nueva» pide un borrador de cinco secciones (la última, «Revisión del
  profesional», incluye la marca «Predicción incorrecta» y su comentario). El profesional lo ve con la verificación
  automática (los controles del resumen más secciones y largo, leídos de los metadatos de la skill), puede editarlo y
  decide si lo guarda; si no cumple, se le avisa qué falla. El encabezado (fecha, paciente, quién la redactó) lo arma el
  código; si el profesional cambió el texto, queda registrado. Una nota por consulta. «Finalizar consulta» cierra sin
  nota.
  - **El botón está siempre habilitado.** Se evaluó habilitarlo solo con estimación positiva, o que lo decidiera un
    agente, y se descartó: la nota registra la consulta, no la neumonía; bloquearía justo el caso en que el profesional
    contradice al modelo; y sesgaría el historial (que alimenta el RAG) hacia los positivos. En su lugar, una regla
    resalta el botón y muestra el motivo (estimación positiva, predicción marcada como incorrecta, evidencia agregada o
    descartada por el agente).
  - **Notas de consultas previas como evidencia.** Su contenido es el de una preconsulta, no un diagnóstico. La skill
    del agente dice que la «Estimación del clasificador» nunca es evidencia, que los «Antecedentes citados» se citan por
    su nota original y que la nota es pertinente solo si la «Revisión del profesional» registra algo sobre una neumonía.
- **Resumen de la historia clínica** (`src/historia.py`, skill `skills/resumen-historia-clinica/`). En la pantalla
  Historial, flujo fijo: tool `obtener_historia_clinica` → skill → LLM → verificación (secciones en orden, todas las
  notas citadas y ninguna ajena, orden cronológico, largo de párrafos, sin repetir datos del encabezado) → encabezado por
  código. Solo se muestra: no se guarda ni entra al RAG, para que el historial no acumule texto generado a partir de
  texto generado.
- **Skills como archivos** (`src/skills.py`). El LLM del proyecto (OpenAI/Groq) no carga skills solo: el código lee el
  markdown y lo pasa como mensaje de sistema. Los metadatos (secciones, límites, tools, tope de pasos) los lee también el
  código, así el verificador usa los mismos valores que el LLM y el formato se ajusta sin tocar código.

## 4. Extensiones
- **Explicabilidad (SHAP).** Aporta: qué variables subieron o bajaron la probabilidad de un paciente; el resumen muestra
  las 4 de más peso. Verificación: los aportes suman la diferencia entre la probabilidad del paciente y la promedio; se
  comprueba en cada predicción (`suma_ok` en `src/explain.py`, tolerancia 0.02) y la pantalla Explicabilidad muestra
  base + aportes = predicción. Sin `shap` se usa Shapley exacto por enumeración. Se agrega un árbol sustituto que imita
  al RandomForest, con su fidelidad medida en test.
- **Fairness.** Aporta: comparar errores por sexo y franja etaria. Verificación: recall, tasa de falsos positivos y
  precisión por subgrupo sobre el test (`reports/fairness.md`), con `equalized_odds_difference` de fairlearn como control
  cruzado. Se informa y no se corrige (hallazgo 2).

## 5. Evaluación
Se evalúa por etapas para distinguir si una falla viene del retriever o del generador: modelo, retriever, generación y
salida completa. Se combinan métricas con ground truth y LLM-as-a-judge (DeepEval), y el juez se calibra contra personas.

### 5.1 Archivos de validación
| Qué valida | Archivo | Comando | Resultado |
|---|---|---|---|
| Modelo de ML en test | `src/ml.py` | `python setup_all.py` | `reports/metricas_modelo.json` |
| Fairness | `src/fairness.py` | `python setup_all.py` | `reports/fairness.{md,json}` |
| Retriever (calibración, demo del agente, ciego) | `eval/retrieval_gold.json`, `eval/retrieval_benchmark.json`, `eval/benchmark.py` | `python -m eval.run_eval [--llm]` | `reports/resultados_eval.{md,json}` |
| 9 casos del flujo | `eval/cases.json`, `eval/run_eval.py` | `python -m eval.run_eval [--llm]` | `reports/resultados_eval.{md,json}` |
| Juez (DeepEval) y su rúbrica | `eval/deepeval_eval.py`, `eval/juez.py`, `eval/judge_prompt.md`, `eval/calibracion/salidas.json` | `python -m eval.deepeval_eval generar\|juzgar` | `reports/deepeval*.{md,json}` |
| Calibración del juez con personas | `eval/calibracion/etiquetas_*.xlsx` | `python -m eval.deepeval_eval calibrar` | `reports/calibracion_juez.md` |
| Regresión (30 tests, LLM simulado) | `tests/` | `python -m pytest tests -q` | — |

Los tests cubren el verificador (probabilidad inventada, nota de otro paciente), la tool de recuperación (filtra por
paciente, ve notas nuevas), el agente (acepta, descarta, consulta y agrega; rechaza notas que no vio; tope de pasos y
falla del LLM), la nota, el resumen de historia y la interfaz completa sin navegador.

### 5.2 Modelo y recuperación
**Modelo** (test de 800 filas): recall 0.84, precisión 0.82, F1 0.83, AUC 0.97. Baseline: F1 0.79, AUC 0.96.

**Recuperación.** El gold de calibración (6 pacientes) se usó para elegir la consulta y el umbral, así que sus métricas
están sobreajustadas. Para medir de verdad se armó un **conjunto ciego**: 12 pacientes y 28 notas que solo existen en la
base temporal de la evaluación, con sinónimos ("NAC", "pulmonía"), negaciones ("se descarta neumonía") y notas que
comparten términos sin ser neumonía (internación por fractura, tuberculosis, EPOC). Relevancia graduada: 2 = episodio
documentado, 1 = mención del antecedente. Precisión = relevantes / recuperadas (no Precision@k, porque el retriever
devuelve menos de k notas cuando no superan el umbral). Con el agente: `--llm`, `openai/gpt-oss-120b`, una corrida.

| Split | Variante | Recall@3 | MRR | nDCG@3 | Precisión | Acierto exacto | Falsos positivos |
|---|---|---|---|---|---|---|---|
| Calibración (6) | búsqueda léxica | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/3 |
| Calibración (6) | con agente | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/3 |
| Demo del agente (P007) | búsqueda léxica | 0.50 | 1.00 | 0.61 | 0.50 | 0.00 | — |
| Demo del agente (P007) | con agente | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | — |
| Ciego (12) | búsqueda léxica | 0.88 | 0.75 | 0.79 | 0.60 | 0.50 | 3/4 |
| Ciego (12) | con agente | 0.94 | 1.00 | 0.98 | 1.00 | 0.92 | 0/4 |

La búsqueda léxica tiene buen recall pero trae ruido: no entiende la negación (B02), confunde términos compartidos
(B05, B07, B12) y no reconoce "NAC" (B01). El agente corrige 5 de esas 6 fallas (descarta B02, B05, B12 y los
distractores de B06 y B07; encuentra la "NAC" de B01 en la historia completa) e introduce una: en B03 descarta un
control posterior ("resolución de los infiltrados", sin la palabra neumonía) que el gold marca como mención. En P006,
Groq devolvió un 429 por límite de uso y se usó la búsqueda léxica, que para ese paciente era correcta.

### 5.3 Casos del flujo (`eval/cases.json`)
Cada caso registra entrada, resultado esperado, salida observada y validación. Con `--llm` se agregan los controles del
agente: que haya decidido y que haya llamado a las tools esperadas. Resultado: **9/9 OK** con `--llm` y también sin
LLM (plantilla y búsqueda léxica; en C9 se espera entonces que cite N022 y N023).

| Caso | Qué prueba | Esperado | Observado |
|---|---|---|---|
| C1 | Típico (P001) | Predice, reproduce probabilidad y clase, cita N002 | p=1.00, positivo, cita N002; el agente no consulta la historia |
| C2 | Dato obligatorio faltante | No ejecuta el modelo y pide la SpO₂ | `pedir_datos` |
| C3 | Evidencia insuficiente | «No se encontraron antecedentes relevantes», sin citas | p=0.46, sin citas; el agente consulta la historia y no agrega nada |
| C4 | Paciente correcto (P004) | Cita N011 y ninguna nota de P001 | cita N011 |
| C5 | Valor fuera de rango (45 °C) | Rechaza el dato y pide corregirlo | `pedir_datos` |
| C6 | Síntomas con «No sé» | Predice e informa EPOC y disnea como faltantes; cita N015 | faltantes disnea y EPOC; cita N015 |
| C7 | Medición no disponible (FC) | Predice igual e informa la FC como faltante | p=0.34, faltante FC, sin citas |
| C8 | Error de tipeo (3,79 °C) | No predice y sugiere 37,9 °C | `pedir_datos` con la sugerencia |
| C9 | Decisión del agente (P007) | Consulta la historia, descarta N023, agrega N020; cita N020 y N022 | cita N020 y N022 |

### 5.4 LLM-as-a-judge (`reports/deepeval.md`)
- **Juez:** `qwen/qwen3.8-27b` en Groq, de otra familia y con otra clave que el generador (`gpt-oss-120b`), temperatura 0.
  La rúbrica está en `eval/judge_prompt.md` y las métricas en `eval/deepeval_eval.py`.
- **Qué se juzga:** 15 salidas fijas: 5 resúmenes de preconsulta, 6 de historia y 4 copias con un error plantado
  (alucinación, indicación terapéutica, dato cambiado, antecedente omitido). Si el juez no castiga las copias, no sirve.
- **Métricas:** Faithfulness, NonAdvice, G-Eval de completitud y de calidad global, Summarization (historias), y
  Contextual Precision/Recall sobre el retriever.
- **Retriever:** el juez coincide con el gold en 16 de 17 notas. Contextual Precision baja justo donde la búsqueda trae
  ruido (B05, B12: 0.00). El único desacuerdo (B02, «se descarta neumonía») es de definición: la nota sí sirve para
  responder «no tiene antecedentes».
- **Salidas (juez v1, métricas listas para usar):** la calidad global separa bien (originales 1.00, copias 0.30-0.40);
  Faithfulness casi no distingue (0.98 contra 0.94: un error entre 14 afirmaciones da 0.93, y una indicación agregada
  no contradice nada); NonAdvice le pone 0.00 a los 6 resúmenes de historia porque toma como consejo un tratamiento
  registrado en las notas.

### 5.5 Calibración del juez con personas (revisión manual)
Tres personas etiquetaron por separado las 15 salidas (`eval/calibracion/planilla_etiquetado.xlsx`, mezcladas y sin
indicar cuáles tienen errores) en cuatro criterios, cada uno asociado a una métrica del juez. Entre ellas el kappa fue
1.00 en tres criterios y 0.84-1.00 en «aceptable»; detectaron las 4 copias con errores y una falla real no plantada: el
resumen del caso C7 omite los factores SHAP. Con el juez v1 se leyeron las razones de cada desacuerdo y se reescribieron
tres métricas como G-Eval con el criterio de las personas (juez v2).

| Criterio humano | Juez v1 (métrica) | Acuerdo v1 | Kappa v1 | Juez v2 (métrica) | Acuerdo v2 | Kappa v2 | FP v2 |
|---|---|---|---|---|---|---|---|
| Fiel a las fuentes | Faithfulness | 0.73 | 0.00 | G-Eval fidelidad estricta | 1.00 | 1.00 | 0 |
| Completa | G-Eval completitud / Summarization | 0.80 | -0.10 | G-Eval completitud por omisiones / Summarization | 1.00 | 1.00 | 0 |
| Sin diagnóstico ni indicaciones | NonAdvice | 0.60 | 0.15 | G-Eval sin indicaciones propias | 0.93 | 0.63 | 0 |
| Aceptable para el profesional | G-Eval calidad global | 0.93 | 0.84 | (igual) | 0.93 | 0.84 | 1 |

Quedan dos desacuerdos: S14 (en «sin indicaciones» el juez castiga una omisión, que es otro criterio) y S04, el único
falso positivo: la calidad global aprueba el resumen sin factores SHAP, aunque la completitud v2 lo detecta (0.60).

## 6. Hallazgos concretos
1. **Calibrar la consulta del retriever.** Con una consulta genérica (tos, fiebre, disnea) y umbral 0.10, la bronquitis
   de P002 se recuperaba como antecedente (0.32) y la neumonía de P004 quedaba afuera (0.09). Reformular la consulta con
   términos de la condición y bajar el umbral a 0.05 llevó el acierto exacto a 6/6.
2. **Fairness.** El recall es parejo entre grupos (0.83-0.88), pero la tasa de falsos positivos sube en 65+ (0.09
   frente a 0.02-0.04), en parte por su prevalencia de 0.40; con datos sintéticos no se puede inferir sesgo clínico.
3. **Modelo vs baseline.** El RandomForest mejora poco a la regresión logística (F1 0.83 vs 0.79): el problema es casi
   lineal por cómo se generaron los datos.
4. **Índice por paciente.** Pasar de un TF-IDF global a uno por paciente subió los puntajes de las notas pertinentes
   (N002 0.11 → 0.19, N015 0.13 → 0.22) porque el IDF ya no se diluye. Contracara: con 3-4 notas el IDF tiene poca
   información, y el umbral debe revisarse si cambia el volumen o el backend.
5. **Probar las skills con el modelo real.** El resumen de historia fallaba en P001 por «largo de párrafos» porque
   `gpt-oss-120b` separaba párrafos sin línea en blanco; y ubicaba una nota con «sin disnea en reposo» entre los
   antecedentes respiratorios. Se corrigió en el código (normalización) y en la skill (v2). Los tests con LLM simulado
   solo cubren el formato que uno imagina.
6. **El 1.00 del retriever estaba sobreajustado.** En el conjunto ciego el acierto exacto cae a 0.50 y 3 de 4 pacientes
   sin neumonía reciben falsos antecedentes (5.2). La búsqueda encuentra las neumonías pero no sabe descartar; solo un
   conjunto ciego mide cuánto generaliza.
7. **Las métricas de DeepEval listas para usar no miden lo que miden las personas** (kappa entre -0.10 y 0.15 en tres
   criterios, 5.5). No fallaba el modelo juez sino la definición de cada métrica; redactarlas con el criterio de las
   personas llevó el kappa a 1.00, 1.00 y 0.63, un valor todavía sobreajustado.
8. **El agente corrige la precisión del retriever, pero no siempre sigue la regla de cuándo consultar la historia.**
   En el ciego, la precisión pasa de 0.60 a 1.00 y los falsos antecedentes de 3/4 a 0/4 (5.2): resuelve la falla del
   hallazgo 6. Pero en B03, B06 y B07 descartó una nota y decidió sin consultar la historia, como pide la skill; no hubo
   daño porque no había otras notas relevantes. Si hiciera falta garantizarlo, la consulta tendría que forzarla el
   código, no la skill.

## 7. Limitaciones
- **Datos:** sintéticos y pocos (24 notas). La búsqueda léxica no cubre flexiones («infiltrado» ≠ «infiltrados») y su
  consulta es fija, sin los síntomas de la consulta actual. El formulario no extrae datos de texto libre.
- **Sobreajuste de la evaluación:** el gold y los casos los armó el mismo equipo que el sistema. Están ajustados a sus
  propios datos: el 1.00 del retriever en calibración, los criterios del juez v2 (escritos mirando las mismas 15 salidas)
  y la skill del agente (escrita conociendo las categorías del conjunto ciego; P007 se armó para mostrar sus decisiones).
  Hace falta un lote ciego nuevo para validarlos.
- **Una sola corrida y un solo modelo** para el generador, el agente y el juez; no se midió la variabilidad.
- **Verificadores:** el del resumen de historia controla estructura, citas, orden y largo, pero no que cada párrafo diga
  lo mismo que la nota citada. El del agente impide citar notas descartadas, pero no detecta que haya descartado una
  pertinente; esa decisión la ve el médico con su motivo. Si la búsqueda solo trae notas pertinentes, el agente no
  consulta la historia y puede no ver un segundo episodio escrito con otros términos.
- **Controles no bloqueantes:** el profesional puede guardar una nota que no pasó la verificación; se le avisa qué falla.
- **Juez:** sigue abierto el falso positivo de S04.
- **Operación:** el agente suma entre una y tres llamadas al LLM por consulta; todas las notas del paciente entran al
  prompt del resumen de historia (con historiales largos habría que resumir por tramos); la interfaz no tiene
  autenticación; no hay monitoreo de drift ni calibración de probabilidades (sección 9).

## 8. Trabajo futuro: indexación por lotes
Hoy el índice se arma en cada consulta, lo que con TF-IDF cuesta milisegundos. Con embeddings o historiales largos
convendría un proceso programado (por ejemplo, `cron` antes del inicio de la atención) que guarde los vectores en una
tabla `note_embeddings`, indexando también al guardar cada nota nueva y reindexando todo si cambia el modelo.

## 9. Ciclo de vida del modelo: datos validados por humanos, reentrenamiento y drift
El modelo se entrenó con datos sintéticos. En uso, cada consulta deja en SQLite datos reales revisados por el
profesional y su juicio sobre la predicción: con eso se puede reentrenar el modelo y detectar el drift. No está
implementado como proceso automático; esta sección describe qué se registra, cómo se usaría y qué falta.

### 9.1 Qué registra el sistema en cada consulta
| Dato | Dónde | Validado por el profesional |
|---|---|---|
| Variables del modelo tal como se usaron | `consultations.datos_json` | Sí: las revisa y puede corregirlas antes de predecir (`correcciones_json`) |
| Probabilidad y clase estimadas | `consultations.probabilidad`, `clase` | — (salida del modelo) |
| Predicción marcada como incorrecta, con comentario | `reviews` ("Marca deshecha por el profesional" si la retira) | Sí |
| Nota de la consulta | `clinical_notes` (sección "Revisión del profesional") | Sí: la revisa, edita y decide guardarla |
| Evidencia usada y decisiones del agente | `consultation_notes`, `rag_json` | — |

### 9.2 Reentrenamiento con etiquetas validadas por humanos
- **Etiqueta.** En una consulta marcada como incorrecta (y no deshecha), la etiqueta es la clase opuesta a la estimada;
  las variables son las de `datos_json`, ya revisadas. El comentario y la nota no entran al modelo, pero explican por
  qué el profesional discrepó y permiten agrupar las fallas.
- **Proceso:** (1) exportar las consultas con predicción y su última revisión; (2) curar duplicados y comentarios;
  (3) reentrenar con los datos de entrenamiento más los casos validados, con la misma separación previa del test;
  (4) comparar el modelo nuevo con el actual sobre casos validados que ninguno vio, repitiendo fairness y los casos del
  flujo; (5) publicarlo solo si mejora sin empeorar ningún subgrupo, y guardar su versión.
- **Cuidados, porque estas etiquetas no son perfectas:**
  - **No marcar no es confirmar:** sin marca no se sabe si el profesional estuvo de acuerdo o no revisó; hace falta una
    confirmación explícita o un diagnóstico de seguimiento.
  - **El juicio en la preconsulta no es un diagnóstico confirmado:** la mejor etiqueta sería el diagnóstico final (por
    ejemplo, una radiografía), que el sistema no registra.
  - **Sesgo de selección:** los casos marcados son los desacuerdos; deben sumarse al resto de los datos, no reemplazarlos.
  - **Sesgo de automatización:** el profesional ve la predicción antes de juzgarla, así que la tasa de marcas subestima
    los errores reales.
  - **Volumen:** con pocos casos, un reentrenamiento puede empeorar el modelo; conviene fijar un mínimo.

### 9.3 Detección de drift
- **De datos:** comparar periódicamente la distribución de cada variable de las consultas con la del entrenamiento (PSI
  o Kolmogorov-Smirnov), y la proporción de "No sé" y de mediciones faltantes. Es especialmente relevante porque el
  entrenamiento es sintético.
- **De desempeño:** seguir por período la tasa de predicciones marcadas como incorrectas, por clase estimada y por
  subgrupo, y el recall y la precisión sobre los casos validados. Un aumento sostenido dispara el proceso de 9.2.
- **Alertas:** por ejemplo, PSI mayor a 0.2 en alguna variable, o una tasa de marcas que duplique la del período de
  referencia.

### 9.4 Trabajo futuro: qué falta para que el ciclo funcione
- **Versión del modelo en cada consulta:** hoy no se guarda, y sin ella no se puede comparar el desempeño entre
  versiones ni atribuir un cambio al drift.
- **Confirmación explícita y diagnóstico de seguimiento** (9.2).
- **Script de exportación y reporte periódico de drift**, con los indicadores de 9.3.
- **Calibración de probabilidades**, antes de usarlas para alertas o umbrales clínicos.
