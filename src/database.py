"""SQLite persistence for demo patients, clinical notes, consultations and reviews."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

import pandas as pd

from src.config import DATA, DB_PATH


@contextmanager
def _connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize():
    patients = pd.read_csv(DATA / "pacientes.csv").to_dict("records")
    notes = pd.read_csv(DATA / "notas_clinicas.csv", dtype=str).fillna("").to_dict("records")
    with _connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS patients (
                paciente_id TEXT PRIMARY KEY,
                nombre TEXT NOT NULL,
                sexo TEXT NOT NULL CHECK (sexo IN ('F', 'M')),
                edad INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS clinical_notes (
                nota_id TEXT PRIMARY KEY,
                paciente_id TEXT NOT NULL REFERENCES patients(paciente_id),
                fecha TEXT NOT NULL,
                tipo TEXT NOT NULL,
                texto TEXT NOT NULL,
                consulta_id INTEGER REFERENCES consultations(consulta_id),
                generador TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_clinical_notes_patient_date
                ON clinical_notes(paciente_id, fecha);
            CREATE TABLE IF NOT EXISTS consultations (
                consulta_id INTEGER PRIMARY KEY AUTOINCREMENT,
                paciente_id TEXT NOT NULL REFERENCES patients(paciente_id),
                creada_en TEXT NOT NULL,
                ruta TEXT NOT NULL,
                datos_json TEXT NOT NULL,
                extra_json TEXT NOT NULL,
                correcciones_json TEXT NOT NULL,
                probabilidad REAL,
                clase TEXT,
                rag_json TEXT NOT NULL,
                notas_descartadas_json TEXT NOT NULL,
                respuesta TEXT NOT NULL,
                generador TEXT,
                verificacion_json TEXT NOT NULL,
                usar_llm INTEGER NOT NULL,
                estado TEXT NOT NULL,
                finalizada_en TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_consultations_patient_date
                ON consultations(paciente_id, creada_en);
            CREATE TABLE IF NOT EXISTS consultation_notes (
                consulta_id INTEGER NOT NULL REFERENCES consultations(consulta_id) ON DELETE CASCADE,
                nota_id TEXT NOT NULL REFERENCES clinical_notes(nota_id),
                orden INTEGER NOT NULL,
                score REAL,
                PRIMARY KEY (consulta_id, nota_id)
            );
            CREATE TABLE IF NOT EXISTS reviews (
                revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                consulta_id INTEGER NOT NULL REFERENCES consultations(consulta_id) ON DELETE CASCADE,
                estado TEXT NOT NULL,
                comentario TEXT,
                resumen_editado TEXT,
                creada_en TEXT NOT NULL
            );
        """)
        note_columns = {row["name"] for row in conn.execute("PRAGMA table_info(clinical_notes)")}
        if "consulta_id" not in note_columns:
            conn.execute(
                "ALTER TABLE clinical_notes ADD COLUMN consulta_id INTEGER REFERENCES consultations(consulta_id)"
            )
        if "generador" not in note_columns:
            conn.execute("ALTER TABLE clinical_notes ADD COLUMN generador TEXT")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_clinical_notes_consultation ON clinical_notes(consulta_id)"
        )
        conn.executemany(
            """INSERT INTO patients (paciente_id, nombre, sexo, edad) VALUES (?, ?, ?, ?)
               ON CONFLICT(paciente_id) DO UPDATE SET
                   nombre = excluded.nombre, sexo = excluded.sexo, edad = excluded.edad""",
            [(str(p["paciente_id"]), str(p["nombre"]), str(p["sexo"]), int(p["edad"])) for p in patients],
        )
        conn.executemany(
            """INSERT INTO clinical_notes (nota_id, paciente_id, fecha, tipo, texto) VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(nota_id) DO UPDATE SET
                   paciente_id = excluded.paciente_id, fecha = excluded.fecha,
                   tipo = excluded.tipo, texto = excluded.texto""",
            [(n["nota_id"], n["paciente_id"], n["fecha"], n["tipo"], n["texto"]) for n in notes],
        )


def list_patients():
    initialize()
    with _connection() as conn:
        rows = conn.execute(
            "SELECT paciente_id, nombre, sexo, edad FROM patients ORDER BY paciente_id"
        ).fetchall()
    return pd.DataFrame([dict(row) for row in rows], columns=["paciente_id", "nombre", "sexo", "edad"])


def get_patient(paciente_id):
    """Datos de un paciente por SQL (`WHERE paciente_id = ?`), o None si no existe."""
    initialize()
    with _connection() as conn:
        row = conn.execute(
            "SELECT paciente_id, nombre, sexo, edad FROM patients WHERE paciente_id = ?", (paciente_id,)
        ).fetchone()
    return dict(row) if row else None


def list_notes(paciente_id=None):
    initialize()
    with _connection() as conn:
        if paciente_id is None:
            rows = conn.execute(
                "SELECT nota_id, paciente_id, fecha, tipo, texto, consulta_id, generador "
                "FROM clinical_notes ORDER BY fecha DESC, nota_id"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT nota_id, paciente_id, fecha, tipo, texto, consulta_id, generador FROM clinical_notes "
                "WHERE paciente_id = ? ORDER BY fecha DESC, nota_id",
                (paciente_id,),
            ).fetchall()
    return pd.DataFrame([dict(row) for row in rows],
                        columns=["nota_id", "paciente_id", "fecha", "tipo", "texto", "consulta_id", "generador"])


def save_consultation(state):
    initialize()
    json_value = lambda value: json.dumps(value, ensure_ascii=False, default=str)
    notes_discarded = [{"nota_id": n["nota_id"], "score": n.get("score")}
                       for n in state.get("notas_descartadas", [])]
    with _connection() as conn:
        cur = conn.execute(
            """INSERT INTO consultations
               (paciente_id, creada_en, ruta, datos_json, extra_json, correcciones_json, probabilidad,
                clase, rag_json, notas_descartadas_json, respuesta, generador, verificacion_json,
                usar_llm, estado)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (state["paciente_id"], datetime.now().isoformat(timespec="seconds"), state["ruta"],
             json_value(state.get("datos", {})), json_value(state.get("extra", {})),
             json_value(state.get("correcciones", [])), state.get("probabilidad"), state.get("clase"),
             json_value(state.get("rag", {})), json_value(notes_discarded),
             state.get("respuesta", state.get("resumen", "")), state.get("generador"),
             json_value(state.get("verificacion", {})), int(bool(state.get("usar_llm"))),
             "necesita_datos" if state["ruta"] == "pedir_datos" else "abierta"),
        )
        consulta_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO consultation_notes (consulta_id, nota_id, orden, score) VALUES (?, ?, ?, ?)",
            [(consulta_id, n["nota_id"], i, n.get("score"))
             for i, n in enumerate(state.get("notas", []), start=1)],
        )
    return consulta_id


def save_review(consulta_id, review):
    initialize()
    with _connection() as conn:
        conn.execute(
            "INSERT INTO reviews (consulta_id, estado, comentario, resumen_editado, creada_en) "
            "VALUES (?, ?, ?, ?, ?)",
            (consulta_id, review["estado"], review.get("comentario"), review.get("resumen_editado"),
             review.get("ts") or datetime.now().isoformat(timespec="seconds")),
        )


def _consultation_with_prediction(conn, consulta_id):
    row = conn.execute("SELECT paciente_id, ruta FROM consultations WHERE consulta_id = ?", (consulta_id,)).fetchone()
    if row is None:
        raise ValueError(f"No existe la consulta {consulta_id}")
    if row["ruta"] != "predecir":
        raise ValueError(f"La consulta {consulta_id} no tiene una predicción")
    return row


def save_consultation_note(consulta_id, fecha, note_text, generator):
    """Guarda la nota que aprobó el profesional para una consulta. Una sola nota por consulta: si ya existe, falla."""
    initialize()
    if not note_text or not note_text.strip():
        raise ValueError("La nota clínica no puede estar vacía")
    if not generator:
        raise ValueError("Falta identificar el generador de la nota")
    with _connection() as conn:
        row = _consultation_with_prediction(conn, consulta_id)
        if conn.execute("SELECT 1 FROM clinical_notes WHERE consulta_id = ?", (consulta_id,)).fetchone():
            raise ValueError(f"La consulta {consulta_id} ya tiene una nota guardada")
        nota_id = f"N{1_000_000 + int(consulta_id):07d}"
        conn.execute(
            """INSERT INTO clinical_notes (nota_id, paciente_id, fecha, tipo, texto, consulta_id, generador)
               VALUES (?, ?, ?, 'consulta', ?, ?, ?)""",
            (nota_id, row["paciente_id"], fecha, note_text.strip(), consulta_id, generator),
        )
    return nota_id


def close_consultation(consulta_id, finalized_at):
    """Cierra la consulta (estado 'finalizada'). No genera ni guarda ninguna nota."""
    initialize()
    with _connection() as conn:
        _consultation_with_prediction(conn, consulta_id)
        cur = conn.execute("UPDATE consultations SET estado = 'finalizada', finalizada_en = ? WHERE consulta_id = ?",
                           (finalized_at, consulta_id))
        if cur.rowcount != 1:
            raise ValueError(f"No se pudo finalizar la consulta {consulta_id}")


def finalize_consultation(consulta_id, finalized_at, note_text, generator):
    """Guarda la nota y cierra la consulta en un paso."""
    nota_id = save_consultation_note(consulta_id, finalized_at, note_text, generator)
    close_consultation(consulta_id, finalized_at)
    return nota_id


def list_consultations(paciente_id):
    initialize()
    json_columns = {
        "datos_json": "datos", "extra_json": "extra", "correcciones_json": "correcciones",
        "rag_json": "rag", "notas_descartadas_json": "notas_descartadas",
        "verificacion_json": "verificacion",
    }
    with _connection() as conn:
        rows = conn.execute(
            "SELECT * FROM consultations WHERE paciente_id = ? ORDER BY consulta_id DESC",
            (paciente_id,),
        ).fetchall()
        consultations = []
        for row in rows:
            item = dict(row)
            for source, target in json_columns.items():
                item[target] = json.loads(item.pop(source))
            item["notas"] = [dict(n) for n in conn.execute(
                "SELECT nota_id, orden, score FROM consultation_notes WHERE consulta_id = ? ORDER BY orden",
                (item["consulta_id"],),
            ).fetchall()]
            consultations.append(item)
    return consultations


def list_reviews(consulta_id):
    initialize()
    with _connection() as conn:
        rows = conn.execute(
            "SELECT revision_id, estado, comentario, resumen_editado, creada_en FROM reviews "
            "WHERE consulta_id = ? ORDER BY revision_id",
            (consulta_id,),
        ).fetchall()
    return [dict(row) for row in rows]
