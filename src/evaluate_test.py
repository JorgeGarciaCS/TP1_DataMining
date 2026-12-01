"""Evaluación ÚNICA del test congelado, con modelo y umbral ya fijados.

Uso:
  python -m src.evaluate_test --model <nombre> [--stage tf1]   # una sola vez por etapa: crea el registro
  python -m src.evaluate_test --verify [--stage tf1]            # reproducibilidad: recalcula y compara con el registro
                                                 # (no se toma ninguna decisión con este resultado)
Si el registro ya existe, el modo normal se niega a correr.

TF1: el test se evalúa por SEGUNDA y última vez, con el modelo v1.0 elegido solo con CV en train.
El registro del TP1 se conserva intacto (reports/test_evaluation_log.json) y el del TF1 va aparte.
"""
import argparse
import datetime as dt
import json
import sys

import joblib
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config as C
from src.data import load_test_for_final_evaluation, sha256_file
from src.evaluation import bootstrap_ci, operating_point
from src.train import VERSION, VERSION_TF1, model_paths

STAGES = {"tp1": (VERSION, C.TEST_LOG), "tf1": (VERSION_TF1, C.TEST_LOG_TF1)}


def _compute(name, version=VERSION, return_preds=False):
    pkl, meta_path = model_paths(name, version)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert sha256_file(pkl) == meta["modelo_sha256"], "El modelo cambió desde que se fijó"
    pipe = joblib.load(pkl)
    X, y, _ = load_test_for_final_evaluation()
    p = pipe.predict_proba(X.drop(columns=[C.ID_COL]))[:, 1]
    thr = meta["umbral_decision"]
    ap = bootstrap_ci(y, p, average_precision_score)
    roc = bootstrap_ci(y, p, roc_auc_score)
    br = bootstrap_ci(y, p, brier_score_loss)
    res = {"pr_auc": ap, "roc_auc": roc, "brier": br, "prevalencia_test": float(y.mean()),
           "punto_operacion": operating_point(y, p, thr)}
    if return_preds:
        return res, meta, pkl, p
    return res, meta, pkl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--stage", choices=list(STAGES), default="tp1")
    a = ap.parse_args()
    version, log_path = STAGES[a.stage]
    if a.verify:
        log = json.loads(log_path.read_text(encoding="utf-8"))
        res, _, _ = _compute(log["modelo"], version)
        same = json.dumps(res["punto_operacion"], sort_keys=True) == json.dumps(log["resultados"]["punto_operacion"], sort_keys=True) \
            and abs(res["pr_auc"][0] - log["resultados"]["pr_auc"][0]) < 1e-12
        print("VERIFICACIÓN:", "IDÉNTICO al registro" if same else "DIFERENTE (revisar)")
        sys.exit(0 if same else 1)
    if log_path.exists():
        sys.exit(f"El test ya fue evaluado en la etapa {a.stage} ({log_path}). No se reevalúa. Use --verify.")
    res, meta, pkl = _compute(a.model, version)
    log = {"fecha_evaluacion": dt.datetime.now().isoformat(timespec="seconds"), "modelo": a.model,
           "version_modelo": version, "etapa": a.stage,
           "n_evaluaciones_del_test_para_decision": 1,
           "nota": ("2.ª y última evaluación del test (la 1.ª fue el TP1). Modelo y umbral fijados solo con "
                    "CV en train; ninguna decisión posterior usa este resultado.") if a.stage == "tf1" else "",
           "test_sha256": sha256_file(C.TEST_PATH), "modelo_sha256": sha256_file(pkl),
           "umbral_fijado_en_train_oof": meta["umbral_decision"], "resultados": res}
    log_path.parent.mkdir(exist_ok=True)
    log_path.write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(log, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
