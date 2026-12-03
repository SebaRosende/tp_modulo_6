# Informe breve · Asistente de preconsulta de neumonía

## 1. Problema, usuarios y alcance
Antes de una consulta, el paciente completa un formulario. El sistema valida los datos, estima la probabilidad de neumonía
con un modelo de ML y recupera antecedentes de su historial para entregar un **resumen al profesional**. Al finalizar la
revisión, un LLM redacta una nota nueva y la guarda en el historial del paciente. **Alcance:** demostración académica con
datos sintéticos; no diagnostica ni recomienda tratamientos.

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
- **RAG**: TF-IDF por defecto (el enunciado admite "RAG o similar"); backend opcional con embeddings multilingües
  (`RETRIEVER=st`). La búsqueda **se restringe al paciente antes de puntuar** y se aplica un umbral de evidencia (`MIN_NOTE_SCORE`).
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

## 6. Hallazgos concretos
1. **Calibración del retriever.** Con una consulta genérica (tos, fiebre, disnea) y umbral 0.10, la nota de bronquitis de P002
   (sin infiltrado) puntuaba 0.32 y se recuperaba como antecedente, mientras que la internación por neumonía de P004 puntuaba 0.09
   y quedaba afuera. Reformular la consulta con términos de la condición y bajar el umbral a 0.05 llevó el acierto exacto a 6/6.
2. **Fairness.** El recall es parejo entre grupos (0.83-0.88), pero la tasa de falsos positivos sube en 65+ (0.09 frente a 0.02-0.04).
   En ese grupo la prevalencia es 0.40, y eso es parte de la explicación; con datos sintéticos no se puede inferir sesgo clínico.
3. **Modelo vs baseline.** El RandomForest mejora poco a la regresión logística (F1 0.83 vs 0.79): el problema es casi lineal por cómo se generaron los datos.

## 7. Limitaciones
Datos sintéticos; 19 notas (el retrieval léxico no cubre flexiones: "infiltrado" ≠ "infiltrados"); el formulario no extrae datos de
texto libre; no hay monitoreo de drift ni calibración de probabilidades (Clase 4); la interfaz y el LLM no tienen autenticación.
