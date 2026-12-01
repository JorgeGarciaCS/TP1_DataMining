"""Contexto de solo lectura para la app (perfiles, punto de operación del test, importancia global).

La app no debe tener cifras escritas a mano: todo lo que muestra sale de aquí o de los metadatos del
modelo. Este script NO entrena ni evalúa nada; solo copia resultados ya calculados de `reports/tf1/`
a `models/contexto_app.json`, que sí entra en la imagen Docker (la carpeta `reports/` no).

Uso: python -m src.contexto_app      (lo ejecuta src.run_tf1 al final)
"""
import json

import pandas as pd

from src import config as C

OUT = C.MODELS_DIR / "contexto_app.json"


def main():
    pointer = json.loads((C.MODELS_DIR / "MODELO_FINAL.json").read_text(encoding="utf-8"))
    errores = json.loads((C.TF1_DIR / "errores.json").read_text(encoding="utf-8"))
    test_log = json.loads(C.TEST_LOG_TF1.read_text(encoding="utf-8"))
    perf = pd.read_csv(C.TF1_DIR / "clustering_perfiles.csv")
    shap_glob = pd.read_csv(C.TF1_DIR / "interpretabilidad_global.csv", index_col=0)
    train = pd.read_csv(C.TRAIN_PATH)

    fnr = {etapa: {r["grupo"]: r["FNR"] for r in errores[f"perfiles_{etapa}"]} for etapa in ("oof", "test")}
    fpr = {etapa: {r["grupo"]: r["FPR"] for r in errores[f"perfiles_{etapa}"]} for etapa in ("oof", "test")}
    perfiles = {}
    for r in perf.itertuples(index=False):
        perfiles[str(int(r.cluster))] = {
            "nombre": r.nombre,
            "n_train": int(r.n),
            "tasa_dropout": float(r.tasa_dropout),
            "ic95": r.ic95,
            "tasa_aprobacion_tipica": float(r.tasa_aprobacion_1s),
            "fnr_oof": fnr["oof"].get(r.nombre),
            "fnr_test": fnr["test"].get(r.nombre),
            "fpr_oof": fpr["oof"].get(r.nombre),
            "fpr_test": fpr["test"].get(r.nombre),
        }

    ctx = {
        "modelo": pointer["modelo"],
        "version": pointer["version"],
        "fuentes": ["reports/tf1/clustering_perfiles.csv", "reports/tf1/errores.json",
                    "reports/test_evaluation_log_tf1.json", "reports/tf1/interpretabilidad_global.csv"],
        "perfiles": perfiles,
        "test": {"n": int(sum(errores["test"]["conteo"].values())),
                 "prevalencia": test_log["resultados"].get("prevalencia_test"),
                 "punto_operacion": test_log["resultados"]["punto_operacion"],
                 "fn_pct_aprobo_todo_1s": errores["test"]["E2_fn_pct_aprobo_todo_1s"]},
        "shap_global": shap_glob["media_abs_shap"].sort_values(ascending=False).round(5).to_dict(),
        # Códigos que aparecen en train: opciones válidas del formulario (el fondo SHAP de 200 alumnos no los
        # tiene todos). Las categorías con < 1 % de frecuencia el modelo las agrupa como "infrecuentes".
        "categorias_train": {c: sorted(int(v) for v in train[c].dropna().unique()) for c in C.CATEGORICAL_COLS},
    }
    OUT.write_text(json.dumps(ctx, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Escrito {OUT.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
