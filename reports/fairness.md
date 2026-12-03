# Fairness por subgrupo (conjunto de test, datos sintéticos)

| Grupo | n | Prevalencia | Recall (TPR) | FPR | Precisión |
|---|---|---|---|---|---|
| sexo=F | 400 | 0.18 | 0.85 | 0.03 | 0.85 |
| sexo=M | 400 | 0.20 | 0.84 | 0.05 | 0.80 |
| franja=18-44 | 296 | 0.08 | 0.88 | 0.02 | 0.78 |
| franja=45-64 | 299 | 0.16 | 0.83 | 0.04 | 0.78 |
| franja=65+ | 205 | 0.40 | 0.84 | 0.09 | 0.86 |

Brecha máxima de recall: sexo 0.01, franja etaria 0.04.
fairlearn equalized_odds_difference: {'sexo': 0.019652392319269893, 'franja': 0.06737207077953132}