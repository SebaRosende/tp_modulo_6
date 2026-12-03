"""Modelo de ML: clasificador de neumonía sobre datos de preconsulta (sintéticos)."""
import json, joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from src.config import DATA, FEATURES, MODELS, SEED, THRESHOLD

MODEL_PATH = MODELS / "modelo.joblib"

def to_frame(df):
    """DataFrame crudo (sexo 'F'/'M') -> columnas del modelo."""
    X = df.copy()
    X["sexo_M"] = (X["sexo"] == "M").astype(float)
    return X[FEATURES].astype(float)

def datos_a_frame(datos):
    """Un dict de datos del paciente (None = 'No sé') -> DataFrame de una fila."""
    fila = {k: (np.nan if v is None else v) for k, v in datos.items()}
    return to_frame(pd.DataFrame([fila]))

def _metricas(y, p):
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "matriz_confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}

def split():
    """Split train/test determinístico (semilla fija). Lo usan el entrenamiento y las explicaciones globales."""
    df = pd.read_csv(DATA / "pacientes_sintetico.csv")
    X, y = to_frame(df), df["neumonia"].values
    # El split se hace ANTES de cualquier preprocesamiento (imputación dentro del Pipeline): sin data leakage
    return df, y, train_test_split(X, y, df, test_size=0.2, stratify=y, random_state=SEED)

def train(verbose=True):
    df, y, (Xtr, Xte, ytr, yte, dtr, dte) = split()
    base = Pipeline([("imp", SimpleImputer(strategy="median")), ("lr", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    base.fit(Xtr, ytr)
    pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                     ("rf", RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1))])
    grid = {"rf__n_estimators": [100, 300], "rf__max_depth": [5, 8, None], "rf__min_samples_leaf": [1, 5]}
    gs = GridSearchCV(pipe, grid, scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
    gs.fit(Xtr, ytr)
    model = gs.best_estimator_
    metrics = {"dataset": {"fuente": "sintético (data/generate_data.py)", "n_total": len(df), "n_train": len(ytr),
                           "n_test": len(yte), "prevalencia_total": float(y.mean()), "target": "neumonia (0/1)"},
               "umbral": THRESHOLD, "mejores_hiperparametros": gs.best_params_, "f1_cv_train": float(gs.best_score_),
               "test_random_forest": _metricas(yte, model.predict_proba(Xte)[:, 1]),
               "test_baseline_regresion_logistica": _metricas(yte, base.predict_proba(Xte)[:, 1])}
    MODELS.mkdir(exist_ok=True)
    bundle = {"pipeline": model, "medianas": Xtr.median().to_dict(), "background": Xtr.sample(100, random_state=SEED)}
    joblib.dump(bundle, MODEL_PATH)
    dte.to_csv(DATA / "test_split.csv", index=False)  # evaluación y fairness se hacen sobre este conjunto
    (MODELS.parent / "reports").mkdir(exist_ok=True)
    (MODELS.parent / "reports" / "metricas_modelo.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if verbose:
        t = metrics["test_random_forest"]; b = metrics["test_baseline_regresion_logistica"]
        print(f"RF test: recall {t['recall']:.2f} precision {t['precision']:.2f} F1 {t['f1']:.2f} AUC {t['roc_auc']:.2f} | "
              f"baseline LR: F1 {b['f1']:.2f} AUC {b['roc_auc']:.2f} | params {gs.best_params_}")
    return bundle, metrics

def load():
    if not MODEL_PATH.exists():
        return train(verbose=False)[0]
    return joblib.load(MODEL_PATH)

def predict_proba(bundle, datos):
    return float(bundle["pipeline"].predict_proba(datos_a_frame(datos))[0, 1])
