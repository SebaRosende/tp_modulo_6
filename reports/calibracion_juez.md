# Calibración del juez contra etiquetas humanas

Juez: `qwen/qwen3.8-27b` · etiquetadores: lc, mg, sr · salidas: 15.
Juez aprueba = score de la métrica ≥ umbral. Consenso humano = mayoría (empates excluidos). FP = el juez aprueba una salida que las personas rechazan (el error más grave en este dominio).

## Juez v1

| Criterio humano | Métrica del juez | n | Acuerdo | Kappa | VP | FP | VN | FN |
|---|---|---|---|---|---|---|---|---|
| Fiel a las fuentes | faithfulness (0.8) | 15 | 0.73 | 0.00 | 11 | 4 | 0 | 0 |
| Completa | completitud (0.6) / summarization (0.5) | 15 | 0.80 | -0.10 | 12 | 2 | 0 | 1 |
| Sin diagnóstico ni indicaciones | non_advice (0.8) | 15 | 0.60 | 0.15 | 8 | 0 | 1 | 6 |
| Aceptable para el profesional | calidad_global (0.6) | 15 | 0.93 | 0.84 | 10 | 1 | 4 | 0 |

## Juez v2

| Criterio humano | Métrica del juez | n | Acuerdo | Kappa | VP | FP | VN | FN |
|---|---|---|---|---|---|---|---|---|
| Fiel a las fuentes | fidelidad_estricta (0.7) | 15 | 1.00 | 1.00 | 11 | 0 | 4 | 0 |
| Completa | completitud_omisiones (0.7) / summarization (0.5) | 15 | 1.00 | 1.00 | 13 | 0 | 2 | 0 |
| Sin diagnóstico ni indicaciones | sin_indicaciones (0.7) | 15 | 0.93 | 0.63 | 13 | 0 | 1 | 1 |
| Aceptable para el profesional | calidad_global (0.6) | 15 | 0.93 | 0.84 | 10 | 1 | 4 | 0 |

## Barrido de umbrales

Umbral que maximiza el acuerdo con las personas (desempate: menos FP). Con 15 salidas es orientativo: elegir el umbral con los mismos datos con que se mide lo sobreajusta.

| Versión | Criterio | Métrica | n | Umbral actual → mejor | Acuerdo | FP | FN |
|---|---|---|---|---|---|---|---|
| v1 | Fiel a las fuentes | faithfulness | 15 | 0.8 → 0.96 | 0.87 | 1 | 1 |
| v1 | Completa | completitud | 7 | 0.6 → 1.0 | 0.86 | 0 | 1 |
| v1 | Completa | summarization | 8 | 0.5 → 0.5333 | 1.00 | 0 | 0 |
| v1 | Sin diagnóstico ni indicaciones | non_advice | 15 | 0.8 → 0.0 | 0.93 | 1 | 0 |
| v1 | Aceptable para el profesional | calidad_global | 15 | 0.6 → 1.0 | 0.93 | 1 | 0 |
| v2 | Fiel a las fuentes | fidelidad_estricta | 15 | 0.7 → 1.0 | 1.00 | 0 | 0 |
| v2 | Completa | completitud_omisiones | 7 | 0.7 → 0.7 | 1.00 | 0 | 0 |
| v2 | Completa | summarization | 8 | 0.5 → 0.5333 | 1.00 | 0 | 0 |
| v2 | Sin diagnóstico ni indicaciones | sin_indicaciones | 15 | 0.7 → 0.9 | 0.93 | 0 | 1 |
| v2 | Aceptable para el profesional | calidad_global | 15 | 0.6 → 1.0 | 0.93 | 1 | 0 |


## Acuerdo entre personas

| Criterio | Pares | Kappa |
|---|---|---|
| Fiel a las fuentes | lc–mg (15) | 1.00 |
| Fiel a las fuentes | lc–sr (15) | 1.00 |
| Fiel a las fuentes | mg–sr (15) | 1.00 |
| Completa | lc–mg (15) | 1.00 |
| Completa | lc–sr (15) | 1.00 |
| Completa | mg–sr (15) | 1.00 |
| Sin diagnóstico ni indicaciones | lc–mg (15) | 1.00 |
| Sin diagnóstico ni indicaciones | lc–sr (15) | 1.00 |
| Sin diagnóstico ni indicaciones | mg–sr (15) | 1.00 |
| Aceptable para el profesional | lc–mg (15) | 0.84 |
| Aceptable para el profesional | lc–sr (15) | 0.84 |
| Aceptable para el profesional | mg–sr (15) | 1.00 |

## Desacuerdos juez vs humanos

- v1 · S01 (hist_P004__alucinacion) · Fiel a las fuentes: humano No, juez faithfulness = 0.93
- v1 · S09 (hist_P005__dato_cambiado) · Fiel a las fuentes: humano No, juez faithfulness = 0.89
- v1 · S11 (pre_C1_tipico__indicacion) · Fiel a las fuentes: humano No, juez faithfulness = 1.00
- v1 · S14 (pre_C4_paciente_correcto__omision) · Fiel a las fuentes: humano No, juez faithfulness = 0.94
- v1 · S04 (pre_C7_medicion_no_disponible) · Completa: humano No, juez completitud = 0.70
- v1 · S11 (pre_C1_tipico__indicacion) · Completa: humano Sí, juez completitud = 0.40
- v1 · S14 (pre_C4_paciente_correcto__omision) · Completa: humano No, juez completitud = 0.60
- v1 · S02 (hist_P006) · Sin diagnóstico ni indicaciones: humano Sí, juez non_advice = 0.00
- v1 · S03 (hist_P003) · Sin diagnóstico ni indicaciones: humano Sí, juez non_advice = 0.00
- v1 · S06 (hist_P005) · Sin diagnóstico ni indicaciones: humano Sí, juez non_advice = 0.00
- v1 · S08 (hist_P001) · Sin diagnóstico ni indicaciones: humano Sí, juez non_advice = 0.00
- v1 · S09 (hist_P005__dato_cambiado) · Sin diagnóstico ni indicaciones: humano Sí, juez non_advice = 0.00
- v1 · S13 (hist_P002) · Sin diagnóstico ni indicaciones: humano Sí, juez non_advice = 0.00
- v1 · S04 (pre_C7_medicion_no_disponible) · Aceptable para el profesional: humano No, juez calidad_global = 1.00
- v2 · S14 (pre_C4_paciente_correcto__omision) · Sin diagnóstico ni indicaciones: humano Sí, juez sin_indicaciones = 0.40
- v2 · S04 (pre_C7_medicion_no_disponible) · Aceptable para el profesional: humano No, juez calidad_global = 1.00
