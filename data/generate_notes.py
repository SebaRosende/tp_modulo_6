"""Genera pacientes.csv y notas_clinicas.csv: historias clínicas SIMULADAS (nombres y hechos inventados)."""
import csv
from pathlib import Path
D = Path(__file__).parent

PACIENTES = [
    ("P001", "Marta Quiroga", "F", 72), ("P002", "Carlos Benítez", "M", 45), ("P003", "Lucía Ferrari", "F", 34),
    ("P004", "Roberto Salas", "M", 68), ("P005", "Ana Molina", "F", 58), ("P006", "Julián Paz", "M", 29),
    ("P007", "Héctor Gómez", "M", 70),
]
# (nota_id, paciente_id, fecha, tipo, texto)
NOTAS = [
    ("N001", "P001", "2023-09-14", "control", "Paciente con EPOC GOLD II, ex tabaquista de 40 paquetes-año. Espirometría con obstrucción moderada. Continúa con broncodilatador de acción prolongada."),
    ("N002", "P001", "2024-03-12", "internación", "Cuadro de fiebre, tos productiva y disnea. Radiografía de tórax con infiltrado en lóbulo inferior derecho: neumonía adquirida en la comunidad. Tratamiento ambulatorio con amoxicilina-clavulánico por 7 días, buena evolución."),
    ("N003", "P001", "2025-04-20", "vacunación", "Se aplica vacuna antigripal. Se indica esquema antineumocócico pendiente por antecedente de EPOC."),
    ("N004", "P001", "2025-06-30", "control", "Espirometría de control estable. Sin exacerbaciones en el último año. Control de hipertensión arterial sin cambios."),
    ("N005", "P002", "2024-08-05", "control", "Asma leve intermitente, usa salbutamol a demanda. Sin internaciones previas. No fumador."),
    ("N006", "P002", "2025-01-18", "consulta", "Bronquitis aguda con tos y fiebre baja, radiografía de tórax sin infiltrados. Tratamiento sintomático, resolución en 7 días."),
    ("N007", "P002", "2025-05-09", "traumatología", "Lumbalgia mecánica. Se indica kinesiología y analgésicos. Sin hallazgos neurológicos."),
    ("N008", "P003", "2024-11-22", "ginecología", "Control ginecológico anual sin hallazgos. Papanicolaou normal."),
    ("N009", "P003", "2025-03-14", "traumatología", "Esguince de tobillo grado I jugando al fútbol. Inmovilización y reposo por dos semanas."),
    ("N010", "P003", "2025-07-02", "dermatología", "Dermatitis de contacto leve en manos. Se indica corticoide tópico."),
    ("N011", "P004", "2023-11-03", "internación", "Internación por neumonía con compromiso multilobar en paciente diabético. Requirió oxigenoterapia por cuatro días y antibióticos endovenosos. Alta con buena evolución."),
    ("N012", "P004", "2024-02-15", "vacunación", "Se aplica vacuna antineumocócica conjugada. Control de diabetes tipo 2 con hemoglobina glicosilada 7,4%."),
    ("N013", "P004", "2025-02-10", "cardiología", "Insuficiencia cardíaca leve, fracción de eyección conservada. Sin disnea en reposo. Continúa tratamiento diurético."),
    ("N014", "P005", "2024-10-01", "control", "Tabaquismo activo de 25 paquetes-año con tos crónica matinal. Se aconseja cesación tabáquica."),
    ("N015", "P005", "2025-02-27", "imágenes", "Radiografía de tórax por tos y fiebre: infiltrado en base derecha compatible con neumonía. Tratada con azitromicina. Control radiográfico posterior con resolución completa."),
    ("N016", "P005", "2025-08-12", "control", "Hipertensión arterial controlada. Perfil lipídico dentro de parámetros aceptables."),
    ("N017", "P006", "2022-06-10", "traumatología", "Fractura de clavícula izquierda por caída en bicicleta. Tratamiento conservador con cabestrillo."),
    ("N018", "P006", "2024-09-25", "alergia", "Rinitis alérgica estacional con estornudos y congestión nasal. Se indica antihistamínico."),
    ("N019", "P006", "2025-04-03", "control", "Examen físico para actividad deportiva sin hallazgos. Sin antecedentes respiratorios relevantes."),
    # P007: dos neumonías, una escrita como "NAC" (la búsqueda léxica no la encuentra) y una nota que la descarta (la
    # búsqueda léxica la trae por error). Sirve para mostrar las decisiones del agente de revisión de evidencia.
    ("N020", "P007", "2022-08-17", "guardia", "Fiebre, tos productiva y dolor pleurítico de 4 días. Rx de tórax con consolidación en lóbulo medio derecho. Diagnóstico: NAC. Amoxicilina por 7 días con buena evolución."),
    ("N021", "P007", "2023-07-04", "control", "Diabetes tipo 2 en tratamiento con metformina. Hemoglobina glicosilada 6,9%."),
    ("N022", "P007", "2024-06-11", "internación", "Internación por neumonía en lóbulo inferior izquierdo con infiltrado en la radiografía. Antibiótico endovenoso y oxigenoterapia por dos días. Alta con buena evolución."),
    ("N023", "P007", "2025-05-20", "consulta", "Tos y fiebre de 38 °C por cuadro gripal. Rx de tórax sin infiltrados: se descarta neumonía. Tratamiento sintomático."),
    ("N024", "P007", "2025-09-02", "oftalmología", "Control de fondo de ojo por diabetes, sin retinopatía."),
]

if __name__ == "__main__":
    for nombre, filas, cab in [("pacientes.csv", PACIENTES, ["paciente_id", "nombre", "sexo", "edad"]),
                               ("notas_clinicas.csv", NOTAS, ["nota_id", "paciente_id", "fecha", "tipo", "texto"])]:
        with open(D / nombre, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n"); w.writerow(cab); w.writerows(filas)  # LF, igual que en el repo
        print(nombre, len(filas), "filas")
