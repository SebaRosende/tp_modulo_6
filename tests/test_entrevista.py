"""La entrevista por chat valida cada respuesta y repregunta. Ejecutar: python -m tests.test_entrevista"""
from src import entrevista

def _correr(respuestas):
    e = entrevista.nuevo({"edad": 34, "sexo": "M"})
    for r in respuestas:
        entrevista.responder(e, r)
    return e

def test_sugiere_correccion_y_registra():
    e = _correr(["tos seca y un poco de fiebre, 3 días", "3.76", "Sí, 37,6"])
    assert e["datos"]["temperatura"] == 37.6
    assert e["correcciones"][0]["original"] == "3,76" and e["correcciones"][0]["por"] == "paciente"
    assert any("¿Quisiste decir 37,6" in t for q, t in e["msgs"] if q == "v")

def test_no_puedo_medir_es_faltante_y_ambigua_repregunta():
    e = _correr(["tos", "38,9 anoche", "91", "26", "Ahora no puedo", "quizás"])
    assert e["datos"]["fc"] is None                       # FC sin medir -> faltante
    assert e["msgs"][-1][0] == "v"                        # "quizás" no es sí/no/no sé -> repregunta
    assert "tos_productiva" not in e["datos"]

def test_fuera_de_rango_sin_sugerencia_repregunta():
    e = _correr(["tos", "38", "150"])
    assert "spo2" not in e["datos"] and "fuera de rango" in e["msgs"][-1][1]

def test_ficha_completa():
    e = _correr(["tos con flema", "38,9", "91", "26", "104", "sí", "sí", "sí", "sí", "tiotropio", "no sé"])
    assert e["fin"]
    f = entrevista.ficha(e)
    assert f["datos"]["epoc"] is True and f["extra"]["alergias"] == "" and f["origen"] == "chat"

if __name__ == "__main__":
    for t in (test_sugiere_correccion_y_registra, test_no_puedo_medir_es_faltante_y_ambigua_repregunta,
              test_fuera_de_rango_sin_sugerencia_repregunta, test_ficha_completa):
        t()
    print("tests de entrevista OK")
