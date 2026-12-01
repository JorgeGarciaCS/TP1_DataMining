"""Interpretabilidad del modelo final (v1.0-tf1): SHAP global/local + importancia por permutación.

Tres vistas complementarias (si coinciden, la conclusión es más sólida):
  1. SHAP (Permutation explainer, en probabilidad, sobre las 30 variables ORIGINALES):
     global (media |SHAP|, beeswarm) y local (casos concretos del test ya evaluado).
  2. Importancia por permutación (sklearn) en una partición interna de train (80/20): mide cuánto
     cae la PR-AUC al desordenar cada variable. No usa el test.
  3. Coeficientes del modelo lineal (si el modelo elegido tiene componente logística).
Precaución documentada: variables del 1.er semestre muy correlacionadas (aprobadas, nota,
evaluaciones) se reparten el crédito; SHAP con masker independiente evalúa combinaciones poco
realistas. Nada de esto es causal.

Uso: python -m src.interpret
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src import config as C
from src.data import load_test_for_final_evaluation, load_train
from src.inference import DropoutPredictor

SHORT = {"Curricular units 1st sem (": "1S ", "Tuition fees up to date": "Pensión al día",
         "Scholarship holder": "Becado", "Age at enrollment": "Edad ingreso",
         "Admission grade": "Nota admisión", "Previous qualification (grade)": "Nota previa",
         "Application mode": "Modo postulación", "Application order": "Orden postulación"}


def short(c: str) -> str:
    for k, v in SHORT.items():
        if c.startswith(k):
            return (v + c[len(k):]).rstrip(")") if k.endswith("(") else v
    return c


def main(n_explain=400):
    plt.switch_backend("Agg")
    C.TF1_FIG.mkdir(parents=True, exist_ok=True)
    pred = DropoutPredictor()
    feats = pred.features
    X, y, df = load_train()
    Xf = X[feats]

    # ---------- 1) SHAP global sobre una muestra de train (explica el modelo, no el desempeño)
    sample = Xf.sample(n_explain, random_state=C.SEED)
    expl = pred._get_explainer()
    sv = expl(sample.to_numpy(), max_evals=2 * len(feats) + 1)
    sv.feature_names = [short(f) for f in feats]
    mean_abs = pd.Series(np.abs(sv.values).mean(0), index=feats).sort_values(ascending=False)
    # signo: correlación entre valor de la variable y su SHAP (positiva => valores altos suben el riesgo)
    sign = pd.Series([np.corrcoef(sample[f], sv.values[:, i])[0, 1] if sample[f].std() > 0 else 0
                      for i, f in enumerate(feats)], index=feats)
    glob = pd.DataFrame({"media_abs_shap": mean_abs, "corr_valor_vs_shap": sign.reindex(mean_abs.index)})

    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP (puntos de probabilidad de deserción) — muestra de train")
    plt.tight_layout(); plt.savefig(C.TF1_FIG / "shap_beeswarm.png", dpi=130, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    top = mean_abs.head(15)[::-1]
    ax.barh([short(c) for c in top.index], top.values, color="#4f81bd")
    ax.set_xlabel("media |SHAP| (puntos de probabilidad)"); ax.set_title("Importancia global (SHAP)")
    fig.tight_layout(); fig.savefig(C.TF1_FIG / "shap_global_bar.png", dpi=130); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, f in zip(axes, ["Curricular units 1st sem (approved)", "Tuition fees up to date", "Age at enrollment"]):
        i = feats.index(f)
        ax.scatter(sample[f] + np.random.default_rng(0).normal(0, .08, len(sample)), sv.values[:, i], s=8, alpha=.5)
        ax.axhline(0, c="gray", lw=.8); ax.set_xlabel(short(f)); ax.set_ylabel("SHAP")
    fig.suptitle("Dependencia: cómo cambia la contribución según el valor"); fig.tight_layout()
    fig.savefig(C.TF1_FIG / "shap_dependencia.png", dpi=130); plt.close(fig)

    # ---------- 2) Permutación en partición interna de train (no toca test)
    Xa, Xb, ya, yb = train_test_split(Xf, y, test_size=0.2, stratify=y, random_state=C.INNER_CV_SEED)
    m = clone(pred.pipeline).fit(Xa, ya)
    pi = permutation_importance(m, Xb, yb, scoring="average_precision", n_repeats=20,
                                random_state=C.SEED, n_jobs=-1)
    perm = pd.DataFrame({"caida_pr_auc_media": pi.importances_mean, "sd": pi.importances_std}, index=feats)
    perm = perm.sort_values("caida_pr_auc_media", ascending=False)
    glob = glob.join(perm)
    glob["rank_shap"] = glob["media_abs_shap"].rank(ascending=False).astype(int)
    glob["rank_perm"] = glob["caida_pr_auc_media"].rank(ascending=False).astype(int)
    glob.to_csv(C.TF1_DIR / "interpretabilidad_global.csv")
    rho = glob[["rank_shap", "rank_perm"]].corr(method="spearman").iloc[0, 1]

    # ---------- 3) Coeficientes (si hay componente lineal)
    lin = pred.pipeline
    if hasattr(lin, "named_estimators_"):
        lin = lin.named_estimators_["lr"]
    coefs = None
    if hasattr(lin, "named_steps") and hasattr(lin.named_steps["model"], "coef_"):
        names = lin.named_steps["prep"].named_steps["ct"].get_feature_names_out()
        coefs = pd.Series(lin.named_steps["model"].coef_[0], index=names).sort_values(key=np.abs, ascending=False)
        coefs.to_csv(C.TF1_DIR / "coeficientes_logreg.csv", header=["coef_estandarizado"])

    # ---------- 4) Explicaciones locales de casos del test (ya evaluado una vez; aquí solo se explica)
    Xt, yt, dft = load_test_for_final_evaluation()
    pt = pred.pipeline.predict_proba(Xt[feats])[:, 1]
    thr = pred.threshold
    cases = {}
    tp = np.where((pt >= thr) & (yt == 1))[0]; fn = np.where((pt < thr) & (yt == 1))[0]
    fp = np.where((pt >= thr) & (yt == 0))[0]
    if len(tp): cases["VP_mas_seguro"] = tp[np.argmax(pt[tp])]
    if len(fn): cases["FN_mas_lejano"] = fn[np.argmin(pt[fn])]
    if len(fp): cases["FP_mas_seguro"] = fp[np.argmax(pt[fp])]
    local = {}
    fig, axes = plt.subplots(1, len(cases), figsize=(6 * len(cases), 4.5))
    for ax, (k, i) in zip(np.atleast_1d(axes), cases.items()):
        tab = pred.explain(Xt.iloc[[i]], top=8)
        local[k] = {"row_id": int(dft.iloc[i][C.ID_COL]), "prob": float(pt[i]), "real": dft.iloc[i][C.TARGET_RAW],
                    "base": tab.attrs["base"], "top": tab.to_dict(orient="records")}
        t = tab.iloc[::-1]
        ax.barh([f"{short(v)} = {x:g}" for v, x in zip(t["variable"], t["valor"])], t["contribucion"],
                color=["#c0504d" if c > 0 else "#4f81bd" for c in t["contribucion"]])
        ax.axvline(0, c="gray", lw=.8)
        ax.set_title(f"{k}\nreal={local[k]['real']}  p={pt[i]:.2f}", fontsize=10)
        ax.set_xlabel("contribución a la prob. (rojo sube el riesgo)")
    fig.tight_layout(); fig.savefig(C.TF1_FIG / "shap_casos_locales.png", dpi=130); plt.close(fig)

    out = {"top10_shap": [short(c) for c in mean_abs.head(10).index],
           "top10_permutacion": [short(c) for c in perm.head(10).index],
           "spearman_rank_shap_vs_perm": float(rho), "casos_locales": local,
           "coef_top10": coefs.head(10).round(3).to_dict() if coefs is not None else None}
    (C.TF1_DIR / "interpretabilidad.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float),
                                                       encoding="utf-8")
    print(glob.head(15).round(4).to_string()); print("spearman", rho)
    return out


if __name__ == "__main__":
    main()
