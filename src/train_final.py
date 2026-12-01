"""Entrena y empaqueta el modelo final del TF1 (v1.0-tf1) con TODO train.

Lee la decisión de `reports/tf1/experimentos.json` (modelo y umbral elegidos solo con CV en train),
guarda pipeline + metadatos, el fondo para SHAP, el segmentador de perfiles y el puntero
`models/MODELO_FINAL.json` que usan la app y la API.

Uso: python -m src.train_final
"""
import json

import joblib

from src import config as C
from src.profiles import ProfileClusterer
from src.data import load_train
from src.train import VERSION_TF1, model_paths, train_and_save


def main():
    exp = json.loads((C.TF1_DIR / "experimentos.json").read_text(encoding="utf-8"))
    name, thr = exp["modelo_elegido"], exp["umbral_oof"]
    row = next(r for r in exp["resumen"] if r["modelo"] == name)
    cv = {k: v for k, v in row.items() if k != "modelo"}
    best = json.loads(C.BEST_PARAMS.read_text(encoding="utf-8")) if C.BEST_PARAMS.exists() else {}
    extra = {"seleccion": "CV repetida 5x5 + bootstrap pareado (ADR-08); umbral en OOF (ADR-09)",
             "politica_umbral": exp["politica_umbral"], "punto_operacion_oof": exp["punto_operacion_oof"],
             "hiperparametros": best.get(name, best), "modelo_tp1": "logreg v0.1-tp1"}
    pipe, meta = train_and_save(name, thr, cv, extra, version=VERSION_TF1)

    X, y, df = load_train()
    feats = meta["features_entrada"]
    df[feats].sample(200, random_state=C.SEED).to_csv(C.MODELS_DIR / "shap_background.csv", index=False)

    clu_meta = json.loads((C.TF1_DIR / "clustering.json").read_text(encoding="utf-8"))
    clu = ProfileClusterer(k=clu_meta["k"]).fit(X[feats])
    clu_path = C.MODELS_DIR / f"perfil_clusterer_v{VERSION_TF1}.joblib"
    joblib.dump(clu, clu_path)

    pkl, meta_path = model_paths(name, VERSION_TF1)
    pointer = {"modelo": name, "version": VERSION_TF1, "joblib": pkl.name, "meta": meta_path.name,
               "background": "shap_background.csv", "clusterer": clu_path.name,
               "cluster_names": clu_meta["nombres"]}
    (C.MODELS_DIR / "MODELO_FINAL.json").write_text(json.dumps(pointer, indent=1, ensure_ascii=False),
                                                     encoding="utf-8")
    print(json.dumps(pointer, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
