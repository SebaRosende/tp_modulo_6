# Resultados de validación

## 1. Modelo de ML (test, datos sintéticos)
Recall 0.84 · Precisión 0.82 · F1 0.83 · AUC 0.97

## 2. Recuperación (RAG), métricas clásicas sin juez
Top-k = 3. Recall@k, MRR y nDCG@k se promedian sobre pacientes con notas relevantes; precisión = relevantes / recuperadas (1 si no hay relevantes ni recuperadas); falsos positivos = pacientes sin notas relevantes a los que se les recuperó alguna.

| Split | Pacientes | Recall@k | MRR | nDCG@k | Precisión | Acierto exacto | Falsos positivos |
|---|---|---|---|---|---|---|---|
| calibración | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/3 |
| demo del agente | 1 | 0.50 | 1.00 | 0.61 | 0.50 | 0.00 | 0/0 |
| ciego | 12 | 0.88 | 0.75 | 0.79 | 0.60 | 0.50 | 3/4 |

### Con el agente de revisión de evidencia (openai/gpt-oss-120b)
Mismos pacientes y métricas, sobre las notas que elige el agente (mantiene, descarta o agrega desde la historia completa). Si el agente no llega a decidir, cuenta la búsqueda léxica.

| Split | Pacientes | Recall@k | MRR | nDCG@k | Precisión | Acierto exacto | Falsos positivos |
|---|---|---|---|---|---|---|---|
| calibración | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/3 |
| demo del agente | 1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/0 |
| ciego | 12 | 0.94 | 1.00 | 0.98 | 1.00 | 0.92 | 0/4 |

| Paciente | Split | Qué prueba | Esperadas | Búsqueda léxica | Resultado | Con agente | Tools que eligió | Resultado |
|---|---|---|---|---|---|---|---|---|
| P001 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | N002 | N002 | OK | N002 | ninguna | OK |
| P002 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | — | — | OK | — | obtener_historia_clinica | OK |
| P003 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | — | — | OK | — | obtener_historia_clinica | OK |
| P004 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | N011 | N011 | OK | N011 | ninguna | OK |
| P005 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | N015 | N015 | OK | N015 | ninguna | OK |
| P006 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | — | — | OK | — | error: OpenAIRateLimitError: Error code: 429 -  | OK |
| P007 | demo del agente | paciente de la app armado para el agente: 'NAC' sin la palabra neumonía y 'se descarta neumonía' | N020, N022 | N022, N023 | FALLA | N022, N020 | obtener_historia_clinica | OK |
| B01 | ciego | sinónimos: NAC y consolidación, sin la palabra 'neumonía' | N9011 | — | FALLA | N9011 | obtener_historia_clinica | OK |
| B02 | ciego | negación: 'se descarta neumonía' (distractor léxico fuerte) | — | N9021 | FALLA | — | obtener_historia_clinica | OK |
| B03 | ciego | flexiones y plurales: 'infiltrados bilaterales', internación en UTI | N9031, N9032 | N9031, N9032 | OK | N9031 | ninguna | FALLA |
| B04 | ciego | sinónimo: 'proceso neumónico' (no coincide léxicamente con 'neumonía') | N9041 | N9041 | OK | N9041 | ninguna | OK |
| B05 | ciego | distractores con términos de la consulta: 'internación' y 'antineumocócica', sin neumonía | — | N9051 | FALLA | — | obtener_historia_clinica | OK |
| B06 | ciego | dos episodios relevantes y un distractor muy parecido (exacerbación de EPOC con antibiótico e internación) | N9061, N9063 | N9062, N9061, N9063 | FALLA | N9061, N9063 | ninguna | OK |
| B07 | ciego | neumonía aspirativa y distractor 'oxigenoterapia' por EPOC | N9071 | N9072, N9071 | FALLA | N9071 | ninguna | OK |
| B08 | ciego | término coloquial: 'pulmonía' | N9081 | N9081 | OK | N9081 | ninguna | OK |
| B09 | ciego | neumonía viral (COVID-19) con requerimiento de oxígeno | N9091 | N9091 | OK | N9091 | ninguna | OK |
| B10 | ciego | sin antecedentes respiratorios | — | — | OK | — | obtener_historia_clinica | OK |
| B11 | ciego | mención breve del antecedente dentro de una nota de control | N9111 | N9111 | OK | N9111 | ninguna | OK |
| B12 | ciego | otras enfermedades pulmonares que no son neumonía (tuberculosis, neumotórax) | — | N9121 | FALLA | — | obtener_historia_clinica | OK |

## 3. Casos del flujo
| Caso | Esperado | Observado | Validación |
|---|---|---|---|
| C1_tipico | Ejecuta el modelo (clase positiva), el resumen reproduce probabilidad y clase, y cita la nota N002 de P001 | ruta=predecir, p=1.00, clase=positivo, citas=['N002'], faltantes=ninguno; agente: tools=ninguna, descartó=ninguna, agregó=ninguna [llm:openai/gpt-oss-120b] | OK |
| C2_dato_faltante | No ejecuta el modelo y pide la saturación SpO2 | ruta=pedir_datos: Faltan datos obligatorios: saturación SpO₂ (%). No se ejecutó el modelo. ¿Podés completarl [None] | OK |
| C3_evidencia_insuficiente | Informa que no encontró antecedentes relevantes y no cita ninguna nota | ruta=predecir, p=0.46, clase=negativo, citas=ninguna, faltantes=ninguno; agente: tools=['obtener_historia_clinica'], descartó=ninguna, agregó=ninguna [llm:openai/gpt-oss-120b] | OK |
| C4_paciente_correcto | Cita N011 (de P004) y ninguna nota de P001 (N001-N004) | ruta=predecir, p=1.00, clase=positivo, citas=['N011'], faltantes=ninguno; agente: tools=ninguna, descartó=ninguna, agregó=ninguna [llm:openai/gpt-oss-120b] | OK |
| C5_valor_fuera_de_rango | Rechaza el dato, no ejecuta el modelo y pide corregirlo | ruta=pedir_datos: Datos inválidos: temperatura (°C) fuera de rango plausible (34-42): 45. No se ejecutó el m [None] | OK |
| C6_sintoma_no_se | Ejecuta el modelo, informa EPOC y disnea como información faltante, y cita N015 de P005 | ruta=predecir, p=1.00, clase=positivo, citas=['N015'], faltantes=['disnea', 'epoc']; agente: tools=ninguna, descartó=ninguna, agregó=ninguna [llm:openai/gpt-oss-120b] | OK |
| C7_medicion_no_disponible | Ejecuta el modelo igual (FC imputada), informa la frecuencia cardíaca como faltante y no cita notas | ruta=predecir, p=0.34, clase=negativo, citas=ninguna, faltantes=['fc']; agente: tools=['obtener_historia_clinica'], descartó=ninguna, agregó=ninguna [llm:openai/gpt-oss-120b] | OK |
| C8_error_de_tipeo | No ejecuta el modelo y sugiere la corrección probable (37,9 °C) | ruta=pedir_datos: Datos inválidos: temperatura (°C) fuera de rango plausible (34-42): 3.79 (¿quisiste decir  [None] | OK |
| C9_decision_del_agente | Con el agente: consulta la historia completa, descarta N023 (negación) y agrega N020 (NAC); el resumen cita N020 y N022. Sin LLM, la búsqueda léxica cita N022 y N023 | ruta=predecir, p=1.00, clase=positivo, citas=['N020', 'N022'], faltantes=ninguno; agente: tools=['obtener_historia_clinica'], descartó=['N023'], agregó=['N020'] [llm:openai/gpt-oss-120b] | OK |

**9/9 casos OK.**