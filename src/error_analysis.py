"""Análisis de errores del modelo final (TF1).

Fuente principal: predicciones OOF de la CV 5x5 (train, 3 539 alumnos) con el umbral fijado ->
cada alumno fue predicho por un modelo que no lo vio. Confirmación: test congelado (885 alumnos),
ya evaluado una única vez; aquí solo se describen sus errores, no se toma ninguna decisión.

Preguntas:
  E1. ¿Los falsos positivos son 'falsas alarmas' o alumnos que sí tienen dificultades? (Enrolled vs Graduate)
  E2. ¿Qué distingue a los desertores no detectados (FN) de los detectados (VP)?
  E3. ¿En qué segmentos/perfiles falla más el modelo? (FNR/FPR con IC de Wilson)
  E4. ¿Las probabilidades están calibradas? (curva de confiabilidad)
  E5. ¿Cuáles son los errores más 'seguros' (casos difíciles)?

Uso: python -m src.error_analysis
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from src import config as C
from src.data import load_test_for_final_evaluation, load_train
from src.evaluation import segment_errors, wilson
from src.inference import DropoutPredictor

KEY = ["Curricular units 1st sem (enrolled)", "Curricular units 1st sem (evaluations)",
       "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)",
       "Tuition fees up to date", "Debtor", "Scholarship holder", "Age at enrollment",
       "Admission grade", "Daytime/evening attendance"]


def outcome(y, p, thr):
    yhat = (p >= thr).astype(int)
    return np.select([(yhat == 1) & (y == 1), (yhat == 0) & (y == 1), (yhat == 1) & (y == 0)],
                     ["VP", "FN", "FP"], "VN")


def describe(df, y, p, thr, cluster_lab, cluster_names, tag):
    d = df.copy()
    d["p"] = p; d["resultado"] = outcome(np.asarray(y), p, thr)
    d["perfil"] = [cluster_names[int(c)] for c in cluster_lab]
    d["edad_banda"] = pd.cut(d["Age at enrollment"], [0, 20, 24, 34, 100], labels=["<=20", "21-24", "25-34", "35+"])
    res = {}
    # E1
    fp_raw = d.loc[d["resultado"] == "FP", C.TARGET_RAW].value_counts()
    neg_raw = d.loc[d[C.TARGET] == 0, C.TARGET_RAW].value_counts()
    res["E1_fp_por_estado_real"] = fp_raw.to_dict()
    res["E1_tasa_fp_enrolled"] = float(fp_raw.get("Enrolled", 0) / neg_raw.get("Enrolled", 1))
    res["E1_tasa_fp_graduate"] = float(fp_raw.get("Graduate", 0) / neg_raw.get("Graduate", 1))
    # E2
    prof = d.groupby("resultado")[KEY].median().T
    prof.loc["n"] = d["resultado"].value_counts()
    prof.loc["prob_media"] = d.groupby("resultado")["p"].mean()
    prof.to_csv(C.TF1_DIR / f"errores_{tag}_perfil_por_resultado.csv")
    fn = d[d["resultado"] == "FN"]
    res["E2_fn_n"] = int(len(fn))
    res["E2_fn_pct_aprobo_todo_1s"] = float((fn["Curricular units 1st sem (approved)"] >= fn["Curricular units 1st sem (enrolled)"]).mean()) if len(fn) else None
    res["E2_fn_pct_pension_al_dia"] = float(fn["Tuition fees up to date"].mean()) if len(fn) else None
    res["E2_vp_pct_pension_al_dia"] = float(d.loc[d["resultado"] == "VP", "Tuition fees up to date"].mean())
    # E3
    segs = []
    for s in ["perfil", "Course", "edad_banda", "Gender", "Scholarship holder", "Debtor",
              "Daytime/evening attendance", "International"]:
        segs.append(segment_errors(d, y, p, thr, s))
    seg = pd.concat(segs)
    seg.to_csv(C.TF1_DIR / f"errores_{tag}_segmentos.csv", index=False)
    # E5
    hard_fn = d[d["resultado"] == "FN"].nsmallest(10, "p")[[C.ID_COL, "p", C.TARGET_RAW, "perfil"] + KEY]
    hard_fp = d[d["resultado"] == "FP"].nlargest(10, "p")[[C.ID_COL, "p", C.TARGET_RAW, "perfil"] + KEY]
    pd.concat({"FN_mas_lejanos": hard_fn, "FP_mas_seguros": hard_fp}).to_csv(C.TF1_DIR / f"errores_{tag}_casos_dificiles.csv")
    res["conteo"] = d["resultado"].value_counts().to_dict()
    return d, seg, res


def main():
    plt.switch_backend("Agg")
    C.TF1_FIG.mkdir(parents=True, exist_ok=True)
    pred = DropoutPredictor()
    thr, feats, name = pred.threshold, pred.features, pred.info["modelo"]
    X, y, df = load_train()
    oof = pd.read_csv(C.TF1_DIR / "oof_predicciones.csv")
    assert (oof["row_id"].to_numpy() == df[C.ID_COL].to_numpy()).all()
    p_oof = oof[name].to_numpy()
    # Perfil: clusterer ajustado en todo train (descriptivo; el clúster no entra al modelo final)
    lab_tr = pred.clusterer.predict(X[feats])
    # El CSV de OOF redondea en el último decimal: tolerancia para que el alumno justo en el umbral
    # (el que lo define) cuente como alerta, igual que en src.experiments.
    d_tr, seg_tr, res_tr = describe(df, y, p_oof, thr - 1e-9, lab_tr, pred.cluster_names, "oof")

    Xt, yt, dft = load_test_for_final_evaluation()
    p_te = pred.pipeline.predict_proba(Xt[feats])[:, 1]
    d_te, seg_te, res_te = describe(dft, yt, p_te, thr, pred.clusterer.predict(Xt[feats]), pred.cluster_names, "test")

    # E4 calibración (OOF y test)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for lab, yy, pp in [("OOF train", y, p_oof), ("Test", yt, p_te)]:
        fy, fx = calibration_curve(yy, pp, n_bins=10, strategy="quantile")
        ax.plot(fx, fy, "o-", label=lab)
    ax.plot([0, 1], [0, 1], "--", c="gray"); ax.axvline(thr, ls=":", c="red", label=f"umbral {thr:.2f}")
    ax.set_xlabel("Probabilidad predicha"); ax.set_ylabel("Frecuencia real de deserción")
    ax.set_title("Curva de confiabilidad"); ax.legend()
    fig.tight_layout(); fig.savefig(C.TF1_FIG / "calibracion.png", dpi=130); plt.close(fig)

    # Figura: FNR/FPR por perfil (OOF)
    s = seg_tr[seg_tr["segmento"] == "perfil"].set_index("grupo")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    idx = np.arange(len(s)); w = .38
    ax.barh(idx - w / 2, s["FNR"], w, label="FNR (desertores no detectados)", color="#c0504d")
    ax.barh(idx + w / 2, s["FPR"], w, label="FPR (falsas alertas)", color="#9bbb59")
    ax.set_yticks(idx, [f"{g} (n={n}, prev={pv:.0%})" for g, n, pv in zip(s.index, s["n"], s["prevalencia"])], fontsize=8)
    ax.legend(fontsize=8); ax.set_title("Errores por perfil (OOF, umbral fijado)")
    fig.tight_layout(); fig.savefig(C.TF1_FIG / "errores_por_perfil.png", dpi=130); plt.close(fig)

    # Figura: distribución de probabilidades por resultado y estado real
    fig, ax = plt.subplots(figsize=(8, 4))
    for raw, col in [("Graduate", "#4f81bd"), ("Enrolled", "#f79646"), ("Dropout", "#c0504d")]:
        ax.hist(d_tr.loc[d_tr[C.TARGET_RAW] == raw, "p"], bins=40, alpha=.55, label=raw, color=col, density=True)
    ax.axvline(thr, ls="--", c="k", label=f"umbral {thr:.2f}")
    ax.set_xlabel("Probabilidad de deserción (OOF)"); ax.legend(); ax.set_title("¿A quién confunde el modelo?")
    fig.tight_layout(); fig.savefig(C.TF1_FIG / "prob_por_estado_real.png", dpi=130); plt.close(fig)

    # Curso con peor FNR (solo grupos con >=20 desertores, IC de Wilson)
    crs = seg_tr[(seg_tr["segmento"] == "Course") & (seg_tr["desertores"] >= 20)].sort_values("FNR", ascending=False)
    out = {"umbral": thr, "modelo": name, "oof": res_tr, "test": res_te,
           "cursos_fnr_mas_alto_oof": crs.head(5)[["grupo", "n", "desertores", "FNR", "FNR_IC95"]].to_dict(orient="records"),
           "perfiles_oof": seg_tr[seg_tr["segmento"] == "perfil"].drop(columns=["segmento"]).to_dict(orient="records"),
           "perfiles_test": seg_te[seg_te["segmento"] == "perfil"].drop(columns=["segmento"]).to_dict(orient="records")}
    (C.TF1_DIR / "errores.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False, default=float)[:4000])
    return out


if __name__ == "__main__":
    main()
