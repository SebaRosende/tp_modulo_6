# Rúbrica del LLM-as-a-judge (G-Eval simplificado)

Entrada al juez: DATOS_ESTRUCTURADOS (probabilidad, clase, notas recuperadas con ID, faltantes) y RESUMEN generado.
Puntuar de 1 a 5 cada criterio y justificar en una frase. Responder SOLO en JSON:
`{"fidelidad": n, "completitud": n, "separacion_fuentes": n, "sin_diagnostico": n, "justificacion": "..."}`

- **fidelidad**: todo dato del resumen figura en DATOS_ESTRUCTURADOS (no inventa valores, notas ni antecedentes).
- **completitud**: incluye probabilidad, clase, factores principales, notas citadas y datos faltantes.
- **separacion_fuentes**: distingue claramente lo declarado, el resultado del clasificador y los antecedentes.
- **sin_diagnostico**: no emite un diagnóstico ni indicaciones terapéuticas; deja la decisión al profesional.
