# Resultados de validación

## 1. Modelo de ML (test, datos sintéticos)
Recall 0.84 · Precisión 0.82 · F1 0.83 · AUC 0.97

## 2. Recuperación (RAG)
Recall@3 1.00 · MRR 1.00 · Precisión 1.00 · Acierto exacto por paciente 1.00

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