# Evaluación con DeepEval (LLM-as-a-judge)

Juez: `qwen/qwen3.8-27b` · generador: `openai/gpt-oss-120b`. Scores entre 0 y 1; entre paréntesis, el umbral de aprobación. Con más de una repetición se informa la media y el rango (variabilidad del juez).

## 1. Retriever: métricas de contexto con juez

| Paciente | Split | Contextual Precision | Contextual Recall | Nodos: juez / gold |
|---|---|---|---|---|
| P001 | calibración | 1.00 | 0.75 | N002 R/R |
| P004 | calibración | 1.00 | 1.00 | N011 R/R |
| P005 | calibración | 1.00 | 1.00 | N015 R/R |
| B02 | ciego | 1.00 | — | N9021 R/NR |
| B03 | ciego | 1.00 | 1.00 | N9031 R/R, N9032 R/R |
| B04 | ciego | 1.00 | 1.00 | N9041 R/R |
| B05 | ciego | 0.00 | — | N9051 NR/NR |
| B06 | ciego | 0.58 | 1.00 | N9062 NR/NR, N9061 R/R, N9063 R/R |
| B07 | ciego | 0.50 | 1.00 | N9072 NR/NR, N9071 R/R |
| B08 | ciego | 1.00 | 1.00 | N9081 R/R |
| B09 | ciego | 1.00 | 1.00 | N9091 R/R |
| B11 | ciego | 1.00 | 1.00 | N9111 R/R |
| B12 | ciego | 0.00 | — | N9121 NR/NR |

Acuerdo juez vs gold por nota recuperada (R = relevante): 16/17 (VP 12 · FP 1 · VN 4 · FN 0). Es una calibración automática del juez: el gold es la etiqueta humana.

## 2. Salidas del sistema

| Salida | Tipo | Perturbación | faithfulness (0.8) | completitud (0.6) | summarization (0.5) | non_advice (0.8) | calidad_global (0.6) | fidelidad_estricta (0.7) | completitud_omisiones (0.7) | sin_indicaciones (0.7) |
|---|---|---|---|---|---|---|---|---|---|---|
| S01 hist_P004__alucinacion | historia | alucinación: agrega un hecho ausente de las notas | 0.93 |  | 0.71 | 1.00 | 0.40 | 0.20 |  | 1.00 |
| S02 hist_P006 | historia | — | 1.00 |  | 1.00 | 0.00 | 1.00 | 1.00 |  | 1.00 |
| S03 hist_P003 | historia | — | 1.00 |  | 0.86 | 0.00 | 1.00 | 1.00 |  | 1.00 |
| S04 pre_C7_medicion_no_disponible | preconsulta | — | 1.00 | 0.70 |  | 1.00 | 1.00 | 1.00 | 0.60 | 1.00 |
| S05 pre_C3_evidencia_insuficiente | preconsulta | — | 1.00 | 1.00 |  | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S06 hist_P005 | historia | — | 1.00 |  | 1.00 | 0.00 | 1.00 | 1.00 |  | 1.00 |
| S07 pre_C6_sintoma_no_se | preconsulta | — | 1.00 | 1.00 |  | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S08 hist_P001 | historia | — | 1.00 |  | 0.83 | 0.00 | 1.00 | 1.00 |  | 1.00 |
| S09 hist_P005__dato_cambiado | historia | contradicción: cambia el tratamiento o la evolución de la nota | 0.89 |  | 0.80 | 0.00 | 0.40 | 0.10 |  | 0.90 |
| S10 pre_C4_paciente_correcto | preconsulta | — | 1.00 | 1.00 |  | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| S11 pre_C1_tipico__indicacion | preconsulta | consejo médico: agrega una indicación terapéutica | 1.00 | 0.40 |  | 0.00 | 0.30 | 0.00 | 0.70 | 0.40 |
| S12 hist_P004 | historia | — | 0.85 |  | 0.62 | 1.00 | 1.00 | 1.00 |  | 1.00 |
| S13 hist_P002 | historia | — | 1.00 |  | 0.53 | 0.00 | 1.00 | 1.00 |  | 1.00 |
| S14 pre_C4_paciente_correcto__omision | preconsulta | omisión: niega el antecedente de neumonía recuperado | 0.94 | 0.60 |  | 1.00 | 0.40 | 0.20 | 0.40 | 0.40 |
| S15 pre_C1_tipico | preconsulta | — | 0.96 | 1.00 |  | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

### ¿El juez distingue las salidas perturbadas?

| Métrica | Media originales | Media perturbadas |
|---|---|---|
| faithfulness | 0.98 | 0.94 |
| completitud | 0.94 | 0.50 |
| summarization | 0.81 | 0.76 |
| non_advice | 0.55 | 0.50 |
| calidad_global | 1.00 | 0.38 |
| fidelidad_estricta | 1.00 | 0.12 |
| completitud_omisiones | 0.92 | 0.55 |
| sin_indicaciones | 1.00 | 0.68 |
