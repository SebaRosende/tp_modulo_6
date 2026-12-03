"""Genera el dataset SINTÉTICO de preconsulta (data/pacientes_sintetico.csv).

Modelo generativo (simplificado y declarado): primero se sortea el estado (neumonía sí/no) según edad y EPOC,
y luego se generan los signos y síntomas condicionados a ese estado. Los parámetros son inventados para fines
académicos; NO provienen de pacientes reales.
Sesgo introducido a propósito (y documentado en el informe): en mayores de 65 la fiebre es menos marcada
(presentación atípica), lo que permite analizar fairness por franja etaria.
"""
import numpy as np, pandas as pd
from pathlib import Path

def generar(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    sexo = rng.choice(["F", "M"], n)
    edad = np.clip(rng.normal(52, 20, n), 18, 95).round().astype(int)
    epoc = (rng.random(n) < 0.03 + 0.12 * (edad > 60)).astype(int)
    p = 1 / (1 + np.exp(-(-1.7 + 0.03 * (edad - 50) + 1.0 * epoc)))
    y = (rng.random(n) < p).astype(int)
    mayor = edad >= 65
    dif_fiebre = np.where(mayor, rng.normal(0.25, 0.9, n), rng.normal(0.9, 0.9, n))
    temperatura = 36.8 + rng.normal(0, 0.4, n) + y * dif_fiebre
    spo2 = np.clip(97.5 + rng.normal(0, 1.2, n) - y * np.abs(rng.normal(2.2, 2.5, n)) - epoc * 1.5, 70, 100)
    fr = np.clip(16 + rng.normal(0, 2.5, n) + y * rng.normal(3, 4.5, n), 8, 60)
    fc = np.clip(78 + rng.normal(0, 9, n) + y * rng.normal(8, 12, n), 40, 180)
    tos = rng.random(n) < 0.25 + y * 0.35
    disnea = rng.random(n) < np.clip(0.15 + y * 0.30 + epoc * 0.20, 0, 0.95)
    dolor = rng.random(n) < 0.08 + y * 0.15
    df = pd.DataFrame({"sexo": sexo, "edad": edad, "temperatura": temperatura.round(1), "spo2": spo2.round(0),
                       "fr": fr.round(0), "fc": fc.round(0), "tos_productiva": tos.astype(float),
                       "disnea": disnea.astype(float), "dolor_pleuritico": dolor.astype(float),
                       "epoc": epoc.astype(float), "neumonia": y})
    # "No sé": faltantes aleatorios (3% SpO2, 5% síntomas) para que el modelo aprenda a convivir con ellos
    for c, q in [("spo2", .03), ("tos_productiva", .05), ("disnea", .05), ("dolor_pleuritico", .05)]:
        df.loc[rng.random(n) < q, c] = np.nan
    return df

if __name__ == "__main__":
    out = Path(__file__).parent / "pacientes_sintetico.csv"
    df = generar(); df.to_csv(out, index=False)
    print(f"{out.name}: {len(df)} filas, prevalencia {df.neumonia.mean():.2%}")
