# Resultados de validación

## 1. Modelo de ML (test, datos sintéticos)
Recall 0.84 · Precisión 0.82 · F1 0.83 · AUC 0.97

## 2. Recuperación (RAG), métricas clásicas sin juez
Top-k = 3. Recall@k, MRR y nDCG@k se promedian sobre pacientes con notas relevantes; precisión = relevantes / recuperadas (1 si no hay relevantes ni recuperadas); falsos positivos = pacientes sin notas relevantes a los que se les recuperó alguna.

| Split | Pacientes | Recall@k | MRR | nDCG@k | Precisión | Acierto exacto | Falsos positivos |
|---|---|---|---|---|---|---|---|
| calibración | 6 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0/3 |
| ciego | 12 | 0.88 | 0.75 | 0.79 | 0.60 | 0.50 | 3/4 |

| Paciente | Split | Qué prueba | Esperadas | Recuperadas | Resultado |
|---|---|---|---|---|---|
| P001 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | N002 | N002 | OK |
| P002 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | — | — | OK |
| P003 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | — | — | OK |
| P004 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | N011 | N011 | OK |
| P005 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | N015 | N015 | OK |
| P006 | calibración | pacientes de la app (usados para calibrar consulta y umbral) | — | — | OK |
| B01 | ciego | sinónimos: NAC y consolidación, sin la palabra 'neumonía' | N9011 | — | FALLA |
| B02 | ciego | negación: 'se descarta neumonía' (distractor léxico fuerte) | — | N9021 | FALLA |
| B03 | ciego | flexiones y plurales: 'infiltrados bilaterales', internación en UTI | N9031, N9032 | N9031, N9032 | OK |
| B04 | ciego | sinónimo: 'proceso neumónico' (no coincide léxicamente con 'neumonía') | N9041 | N9041 | OK |
| B05 | ciego | distractores con términos de la consulta: 'internación' y 'antineumocócica', sin neumonía | — | N9051 | FALLA |
| B06 | ciego | dos episodios relevantes y un distractor muy parecido (exacerbación de EPOC con antibiótico e internación) | N9061, N9063 | N9062, N9061, N9063 | FALLA |
| B07 | ciego | neumonía aspirativa y distractor 'oxigenoterapia' por EPOC | N9071 | N9072, N9071 | FALLA |
| B08 | ciego | término coloquial: 'pulmonía' | N9081 | N9081 | OK |
| B09 | ciego | neumonía viral (COVID-19) con requerimiento de oxígeno | N9091 | N9091 | OK |
| B10 | ciego | sin antecedentes respiratorios | — | — | OK |
| B11 | ciego | mención breve del antecedente dentro de una nota de control | N9111 | N9111 | OK |
| B12 | ciego | otras enfermedades pulmonares que no son neumonía (tuberculosis, neumotórax) | — | N9121 | FALLA |

## 3. Casos del agente
| Caso | Esperado | Observado | Validación |
|---|---|---|---|
| C1_tipico | Ejecuta el modelo (clase positiva), el resumen reproduce probabilidad y clase, y cita la nota N002 de P001 | ruta=predecir, p=1.00, clase=positivo, citas=['N002'], faltantes=ninguno [llm:openai/gpt-oss-120b] | OK |
| C2_dato_faltante | No ejecuta el modelo y pide la saturación SpO2 | ruta=pedir_datos: Faltan datos obligatorios: saturación SpO₂ (%). No se ejecutó el modelo. ¿Podés completarl [None] | OK |
| C3_evidencia_insuficiente | Informa que no encontró antecedentes relevantes y no cita ninguna nota | ruta=predecir, p=0.46, clase=negativo, citas=ninguna, faltantes=ninguno [llm:openai/gpt-oss-120b] | OK |
| C4_paciente_correcto | Cita N011 (de P004) y ninguna nota de P001 (N001-N004) | ruta=predecir, p=1.00, clase=positivo, citas=['N011'], faltantes=ninguno [llm:openai/gpt-oss-120b] | OK |
| C5_valor_fuera_de_rango | Rechaza el dato, no ejecuta el modelo y pide corregirlo | ruta=pedir_datos: Datos inválidos: temperatura (°C) fuera de rango plausible (34-42): 45. No se ejecutó el m [None] | OK |
| C6_sintoma_no_se | Ejecuta el modelo, informa EPOC y disnea como información faltante, y cita N015 de P005 | ruta=predecir, p=1.00, clase=positivo, citas=['N015'], faltantes=['disnea', 'epoc'] [llm:openai/gpt-oss-120b] | OK |
| C7_medicion_no_disponible | Ejecuta el modelo igual (FC imputada), informa la frecuencia cardíaca como faltante y no cita notas | ruta=predecir, p=0.34, clase=negativo, citas=ninguna, faltantes=['fc'] [llm:openai/gpt-oss-120b] | OK |
| C8_error_de_tipeo | No ejecuta el modelo y sugiere la corrección probable (37,9 °C) | ruta=pedir_datos: Datos inválidos: temperatura (°C) fuera de rango plausible (34-42): 3.79 (¿quisiste decir  [None] | OK |

**8/8 casos OK.**