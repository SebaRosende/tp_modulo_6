"""El verificador debe detectar resúmenes defectuosos (simulan un LLM que alucina). Ejecutar: python -m tests.test_verificador"""
from src import nodes

def _estado(resumen, paciente="P003", generador="llm:fake"):
    d = dict(edad=34, sexo="F", temperatura=38.6, spo2=90, fr=26, fc=110, tos_productiva=True, disnea=True, dolor_pleuritico=False, epoc=None)
    s = {"paciente_id": paciente, "datos": d, "usar_llm": False}
    s.update(nodes.validar(s)); s.update(nodes.predecir(s)); s.update(nodes.recuperar(s))
    s.update({"resumen": resumen, "generador": generador}); return s

def test_detecta_probabilidad_incorrecta_y_nota_ajena():
    s = _estado("La probabilidad es 0.12, clase negativo. Antecedente: [N002]. Sin faltantes.")
    v = nodes.verificar(s)
    assert not v["verificacion"]["probabilidad_reproducida"]
    assert not v["verificacion"]["citas_solo_notas_recuperadas_del_paciente"]     # N002 es de P001
    assert v["generador"].startswith("plantilla (fallback")                       # se reemplaza por la plantilla
    assert "No se encontraron antecedentes relevantes" in v["respuesta"]

def test_resumen_correcto_pasa():
    s = _estado("", generador="plantilla"); s.update(nodes.resumir(s))
    assert nodes.verificar(s)["verificacion"]["ok"]

def test_detecta_cita_a_nota_descartada():
    """Un resumen que se apoya en una nota debajo del umbral se detecta y se reemplaza por la plantilla."""
    s = _estado("", paciente="P001", generador="plantilla"); s.update(nodes.resumir(s))
    descartada = s["notas_descartadas"][0]["nota_id"]
    s.update({"resumen": s["resumen"] + f" Última radiografía según [{descartada}].", "generador": "llm:fake"})
    v = nodes.verificar(s)
    assert not v["verificacion"]["sin_citas_a_notas_descartadas"] and v["generador"].startswith("plantilla (fallback")

def test_validar_sugiere_correccion():
    d = dict(edad=34, sexo="F", temperatura=3.79, spo2=96, fr=18, fc=None, tos_productiva=False, disnea=False,
             dolor_pleuritico=False, epoc=False)
    v = nodes.validar({"datos": d})
    assert v["ruta"] == "pedir_datos" and v["sugerencias"] == {"temperatura": 37.9}
    v = nodes.validar({"datos": {**d, "temperatura": 37.9}})
    assert v["ruta"] == "predecir" and v["faltantes_med"] == ["fc"]          # FC sin medir: el modelo corre igual

if __name__ == "__main__":
    test_detecta_probabilidad_incorrecta_y_nota_ajena(); test_resumen_correcto_pasa()
    test_detecta_cita_a_nota_descartada(); test_validar_sugiere_correccion(); print("tests OK")
