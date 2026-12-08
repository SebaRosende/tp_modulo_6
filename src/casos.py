"""Fichas de ejemplo para la interfaz (botón "Cargar ejemplo preparado"). Reutiliza los datos de eval/cases.json y
agrega lo declarado que no entra al modelo (motivo, medicación, alergias). P001 es un caso con antecedentes;
P003, uno sin antecedentes con un error de tipeo (3,79 °C) y el pulso sin medir; P007 muestra las decisiones del
agente de revisión de evidencia (descarta una negación y agrega una neumonía escrita como "NAC")."""
import json
from src.config import ROOT

EXTRA = {
    "P001": {"motivo": "Tos con flema y fiebre desde hace 5 días", "fiebre": True,
             "medicacion": "Broncodilatador de acción prolongada", "alergias": ""},
    "P002": {"motivo": "Tos y fiebre desde ayer", "fiebre": True, "medicacion": "Salbutamol a demanda", "alergias": "Ninguna"},
    "P003": {"motivo": "Tos seca y algo de fiebre desde hace 3 días", "fiebre": True, "medicacion": "Ninguna",
             "alergias": "Ninguna"},
    "P004": {"motivo": "Fiebre, tos con flema y falta de aire", "fiebre": True, "medicacion": "Metformina, diurético",
             "alergias": "Penicilina"},
    "P005": {"motivo": "Tos con flema y fiebre de 4 días", "fiebre": True, "medicacion": "Enalapril", "alergias": "Ninguna"},
    "P006": {"motivo": "Me siento muy caliente", "fiebre": True, "medicacion": "Antihistamínico", "alergias": "Ninguna"},
    "P007": {"motivo": "Fiebre, tos con flema y dolor en el costado al respirar", "fiebre": True,
             "medicacion": "Metformina", "alergias": "Ninguna"},
}
# Sobrescrituras para el caso de P003 (valor mal tipeado y pulso sin medir)
FORM_OVERRIDE = {"P003": {"temperatura": "3,79", "fc": ""}}

def ejemplo(pid):
    """Ficha de ejemplo en formato de formulario: números como texto ('' = no medido), síntomas True/False/None."""
    casos = {c["paciente_id"]: c for c in json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))}
    if pid not in casos:
        return None
    d = dict(casos[pid]["datos"])
    num = {k: ("" if d.get(k) is None else f"{d[k]:g}".replace(".", ",")) for k in ("edad", "temperatura", "spo2", "fr", "fc")}
    num.update(FORM_OVERRIDE.get(pid, {}))
    return {"num": num, "sexo": d["sexo"], "sint": {k: d.get(k) for k in ("tos_productiva", "disnea", "dolor_pleuritico", "epoc")},
            "extra": dict(EXTRA.get(pid, {}))}
