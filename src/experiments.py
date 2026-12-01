"""Experimentación sistemática del TF1: Optuna (CV interna) + comparación pareada 5x5 + MLflow.

Diseño (evita elegir y evaluar con los mismos folds):
  1. --tune     Optuna (TPE, semilla fija) maximiza PR-AUC en una CV estratificada 5-fold con
                semilla INNER_CV_SEED (distinta a la CV externa). Cada trial queda en MLflow.
  2. --compare  Los candidatos (baselines, modelos TP1 y modelos TF1 ajustados) se evalúan con la
                MISMA CV repetida 5x5 del TP1 (folds idénticos => comparación pareada), más
                bootstrap pareado sobre las predicciones OOF. Regla de selección ADR-08.
  El test congelado NO se toca aquí.

Uso:
  python -m src.experiments --tune --compare
  mlflow ui --backend-store-uri sqlite:///mlflow.db     # explorar corridas
"""
import argparse
import json
import time

import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src import config as C
from src.data import load_train, sha256_file
from src.evaluation import (choose_threshold, cross_validate_oof, operating_point,
                            paired_bootstrap_diff, paired_differences, summarize_folds)
from src.models import BASELINES, MODELS, SIMPLICITY_ORDER, TF1_MODELS, make_model

N_TRIALS = {"logreg_tuned": 40, "hgb_tuned": 40}
REFERENCE = "logreg"  # modelo seleccionado en el TP1


def _mlflow_setup():
    mlflow.set_tracking_uri(C.MLFLOW_URI)
    exp = mlflow.get_experiment_by_name(C.MLFLOW_EXPERIMENT)
    if exp is None:
        mlflow.create_experiment(C.MLFLOW_EXPERIMENT, artifact_location=C.MLFLOW_ARTIFACTS)
    elif not exp.artifact_location.startswith(("file:", "/")) and ":" not in exp.artifact_location[:3]:
        # rutas relativas (portabilizadas): MLflow las resuelve desde el directorio actual
        import os
        os.chdir(C.ROOT)
    mlflow.set_experiment(C.MLFLOW_EXPERIMENT)


def search_space(trial: optuna.Trial, name: str) -> dict:
    if name == "logreg_tuned":
        return {"C": trial.suggest_float("C", 1e-3, 10.0, log=True),
                "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    if name == "hgb_tuned":
        return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_iter": trial.suggest_int("max_iter", 100, 800, step=50),
                "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 4, 48),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 120),
                "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0),
                "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"])}
    raise ValueError(name)


def tune(name: str, X, y, n_trials: int) -> dict:
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=C.INNER_CV_SEED)
    with mlflow.start_run(run_name=f"optuna_{name}") as parent:
        mlflow.set_tags({"fase": "tuning", "modelo": name, "cv": "StratifiedKFold(5) inner seed 2026"})

        def objective(trial):
            params = search_space(trial, name)
            t0 = time.time()
            scores = cross_val_score(make_model(name, params=params), X, y, cv=inner,
                                     scoring="average_precision", n_jobs=-1)
            with mlflow.start_run(run_name=f"{name}_trial{trial.number:03d}", nested=True):
                mlflow.set_tags({"fase": "tuning_trial", "modelo": name, "parent": parent.info.run_id})
                mlflow.log_params({k: str(v) for k, v in params.items()})
                mlflow.log_metrics({"inner_pr_auc_mean": scores.mean(), "inner_pr_auc_sd": scores.std(ddof=1),
                                    "seconds": time.time() - t0})
            return scores.mean()

        study = optuna.create_study(direction="maximize", study_name=name,
                                    sampler=optuna.samplers.TPESampler(seed=C.SEED))
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        best = dict(study.best_params)
        mlflow.log_params({f"best_{k}": str(v) for k, v in best.items()})
        mlflow.log_metric("best_inner_pr_auc", study.best_value)
        trials = study.trials_dataframe(attrs=("number", "value", "params", "duration"))
        trials["duration"] = trials["duration"].dt.total_seconds()
        path = C.TF1_DIR / f"optuna_{name}_trials.csv"
        trials.to_csv(path, index=False)
        mlflow.log_artifact(str(path))
        try:  # importancia de hiperparámetros (fANOVA) para el informe
            imp = optuna.importance.get_param_importances(study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=C.SEED))
        except Exception:  # pragma: no cover
            imp = {}
    return {"best_params": best, "best_inner_pr_auc": study.best_value, "n_trials": n_trials,
            "param_importance": {k: float(v) for k, v in imp.items()}}


def run_tuning(X, y):
    C.TF1_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, n in N_TRIALS.items():
        print(f"[tune] {name}: {n} trials")
        out[name] = tune(name, X, y, n)
    best = {k: v["best_params"] for k, v in out.items()}
    C.BEST_PARAMS.write_text(json.dumps(best, indent=1), encoding="utf-8")
    (C.TF1_DIR / "optuna_resumen.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def select_model(summary: pd.DataFrame, oof: dict, y, folds: dict) -> tuple[str, pd.DataFrame]:
    """ADR-08: el mejor por PR-AUC OOF solo desplaza a uno más simple si la diferencia es 'real':
    IC95 bootstrap pareado excluye 0 Y |media| >= 1 sd de las diferencias por fold."""
    cands = [m for m in SIMPLICITY_ORDER if m in summary.index]
    best = summary.loc[cands, "pr_auc_media"].idxmax()
    rows = []
    for m in cands:
        if m == best:
            continue
        d, lo, hi = paired_bootstrap_diff(y, oof[best], oof[m])
        fd = folds[best]["pr_auc"].to_numpy() - folds[m]["pr_auc"].to_numpy()
        rows.append({"mejor": best, "vs": m, "dif_pr_auc_oof": d, "ic95_lo": lo, "ic95_hi": hi,
                     "dif_folds_media": fd.mean(), "dif_folds_sd": fd.std(ddof=1),
                     "real": bool(lo > 0 and abs(fd.mean()) >= fd.std(ddof=1))})
    tab = pd.DataFrame(rows)
    not_real = set(tab.loc[~tab["real"], "vs"]) if len(tab) else set()
    chosen = next(m for m in cands if m == best or m in not_real)
    return chosen, tab


def run_compare(X, y):
    names = ["dummy_prior", "regla_aprobadas0"] + MODELS + TF1_MODELS
    folds, oof = {}, {}
    for name in names:
        t0 = time.time()
        print(f"[compare] {name}")
        folds[name], oof[name] = cross_validate_oof(make_model(name), X, y)
        with mlflow.start_run(run_name=f"cv5x5_{name}"):
            mlflow.set_tags({"fase": "comparacion_5x5", "modelo": name,
                             "train_sha256": sha256_file(C.TRAIN_PATH)})
            if name in TF1_MODELS and name != "ensemble_lr_hgb":
                mlflow.log_params({k: str(v) for k, v in json.loads(C.BEST_PARAMS.read_text())[name].items()})
            f = folds[name]
            mlflow.log_metrics({f"{m.replace('@', '_at_')}_mean": f[m].mean() for m in ["pr_auc", "roc_auc", "brier", "f1@0.5"]}
                               | {f"{m}_sd": f[m].std(ddof=1) for m in ["pr_auc", "roc_auc", "brier"]}
                               | {"pr_auc_oof_global": average_precision_score(y, oof[name]),
                                  "seconds": time.time() - t0})
    summary = summarize_folds(folds)
    pairs = paired_differences(folds, REFERENCE)
    boot = []
    for name in names:
        if name == REFERENCE:
            continue
        d, lo, hi = paired_bootstrap_diff(y, oof[name], oof[REFERENCE])
        boot.append({"modelo": name, "dif_vs_tp1": d, "ic95_lo": lo, "ic95_hi": hi})
    pairs = pairs.join(pd.DataFrame(boot).set_index("modelo"))
    chosen, sel = select_model(summary, oof, y, folds)
    thr, p_, r_ = choose_threshold(y, oof[chosen], min_recall=C.MIN_RECALL)
    op = operating_point(y, oof[chosen], thr)

    C.TF1_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(C.TF1_DIR / "cv5x5_resumen.csv")
    pairs.to_csv(C.TF1_DIR / "cv5x5_vs_tp1.csv")
    sel.to_csv(C.TF1_DIR / "seleccion_modelo.csv", index=False)
    pd.concat({k: v for k, v in folds.items()}, names=["modelo"]).to_csv(C.TF1_DIR / "cv5x5_folds.csv")
    oof_df = pd.DataFrame({"row_id": X[C.ID_COL].to_numpy(), "y": y.to_numpy(), **oof})
    oof_df.to_csv(C.TF1_DIR / "oof_predicciones.csv", index=False)
    res = {"modelo_elegido": chosen, "umbral_oof": thr, "punto_operacion_oof": op,
           "politica_umbral": f"max precisión con recall OOF >= {C.MIN_RECALL}",
           "resumen": summary.reset_index().to_dict(orient="records"),
           "seleccion": sel.to_dict(orient="records")}
    (C.TF1_DIR / "experimentos.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    with mlflow.start_run(run_name="seleccion_final"):
        mlflow.set_tags({"fase": "seleccion", "modelo_elegido": chosen})
        mlflow.log_metrics({"umbral_oof": thr, "recall_oof": op["recall"], "precision_oof": op["precision"]})
        for f in ["cv5x5_resumen.csv", "cv5x5_vs_tp1.csv", "seleccion_modelo.csv"]:
            mlflow.log_artifact(str(C.TF1_DIR / f))
    print(summary.round(4).to_string())
    print("Elegido:", chosen, "umbral", round(thr, 4), op)
    return res


def portable_mlflow_paths():
    """MLflow guarda rutas absolutas de artefactos; se reescriben como relativas a la raíz del repo
    para que `mlflow ui` (lanzado desde la raíz) funcione en cualquier PC tras clonar."""
    import sqlite3
    root = C.ROOT.as_posix()
    con = sqlite3.connect(C.ROOT / "mlflow.db")
    for prefix in (f"file://{root}/", f"{root}/"):
        con.execute("UPDATE runs SET artifact_uri = REPLACE(artifact_uri, ?, '') WHERE artifact_uri LIKE ?",
                    (prefix, prefix + "%"))
        con.execute("UPDATE experiments SET artifact_location = REPLACE(artifact_location, ?, '') "
                    "WHERE artifact_location LIKE ?", (prefix, prefix + "%"))
    con.commit(); con.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    _mlflow_setup()
    X, y, _ = load_train()
    if a.tune:
        run_tuning(X, y)
    if a.compare:
        run_compare(X, y)
    portable_mlflow_paths()


if __name__ == "__main__":
    main()
