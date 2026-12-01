"""Técnica adicional del TF1: segmentación de perfiles con K-Means + PCA (solo train).

Para qué sirve en ESTE problema (no es decorativa):
  1. Describir perfiles de estudiante al cierre del 1.er semestre y su tasa de deserción.
  2. Análisis de errores: ¿en qué perfil falla más el modelo? (FNR/FPR por clúster).
  3. Hipótesis verificable: ¿agregar la pertenencia a clúster como variable mejora al modelo?
     Se prueba con la misma CV 5x5 pareada; el clúster se ajusta DENTRO de cada fold (sin fuga).

Uso: python -m src.clustering
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.data import load_train
from src.profiles import PROFILE_COLS, RATIO, ProfileClusterer, profile_matrix  # noqa: F401

K_RANGE = range(2, 9)


def make_model_with_cluster(base_name: str, k: int):
    """Mismo modelo + one-hot del clúster (ajustado en el fold de entrenamiento)."""
    from src.models import make_model
    base = make_model(base_name)
    prep, model = base.named_steps["prep"], base.named_steps["model"]
    return Pipeline([("prep", FeatureUnion([("base", prep), ("cluster", ProfileClusterer(k))])),
                     ("model", model)])


def choose_k(X) -> pd.DataFrame:
    """Silhouette e inercia por k + estabilidad (ARI entre 5 semillas). Solo train."""
    base = ProfileClusterer(k=2).fit(X)
    E = base.embed(X)
    rows = []
    for k in K_RANGE:
        labs = [KMeans(n_clusters=k, n_init=20, random_state=s).fit_predict(E) for s in range(5)]
        km = KMeans(n_clusters=k, n_init=20, random_state=C.SEED).fit(E)
        ari = np.mean([adjusted_rand_score(labs[0], l) for l in labs[1:]])
        rows.append({"k": k, "silhouette": silhouette_score(E, km.labels_, random_state=C.SEED),
                     "inercia": km.inertia_, "estabilidad_ARI": ari,
                     "tam_min_cluster": int(np.bincount(km.labels_).min())})
    return pd.DataFrame(rows)


def pick_k(tab: pd.DataFrame, min_size=100, min_ari=0.9) -> int:
    """Mayor silhouette entre los k estables (ARI>=0.9), sin clústeres diminutos y con k>=3
    (k=2 suele separar solo 'aprobó todo' vs 'no aprobó nada', ya capturado por la regla baseline)."""
    ok = tab[(tab["k"] >= 3) & (tab["tam_min_cluster"] >= min_size) & (tab["estabilidad_ARI"] >= min_ari)]
    ok = ok if len(ok) else tab[tab["k"] >= 3]
    return int(ok.sort_values("silhouette", ascending=False).iloc[0]["k"])


def wilson(k, n, z=1.96):
    ph = k / n; den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den; h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return max(0.0, c - h), min(1.0, c + h)


def profile_table(X, df, labels) -> pd.DataFrame:
    Z = profile_matrix(X)
    Z["cluster"] = labels
    prof = Z.groupby("cluster").median(numeric_only=True)
    prof.insert(0, "n", Z.groupby("cluster").size())
    g = df.assign(cluster=labels).groupby("cluster")
    prof.insert(1, "tasa_dropout", g[C.TARGET].mean())
    prof.insert(2, "ic95", [f"[{a:.2f}, {b:.2f}]" for a, b in
                            (wilson(int(s), int(n)) for s, n in zip(g[C.TARGET].sum(), g.size()))])
    prof.insert(3, "pct_enrolled", g[C.TARGET_RAW].apply(lambda s: (s == "Enrolled").mean()))
    prof.insert(4, "pct_graduate", g[C.TARGET_RAW].apply(lambda s: (s == "Graduate").mean()))
    # Medias de binarias (proporciones) son más legibles que medianas
    for b in ["Debtor", "Tuition fees up to date", "Scholarship holder", "Displaced", "Daytime/evening attendance"]:
        prof[b] = Z.groupby("cluster")[b].mean()
    return prof


def name_clusters(prof: pd.DataFrame) -> dict:
    """Nombres descriptivos derivados de los números (no a mano), para el informe y la app."""
    names = {}
    for c, r in prof.iterrows():
        if r[RATIO] < 0.2:
            base = "Sin avance académico"
        elif r[RATIO] < 0.8:
            base = "Avance parcial"
        else:
            base = "Avance completo"
        extra = []
        if r["Tuition fees up to date"] < 0.7 or r["Debtor"] > 0.3:
            extra.append("con problemas de pago")
        if r["Age at enrollment"] >= 25:
            extra.append("mayores/nocturno" if r["Daytime/evening attendance"] < 0.7 else "mayores")
        if r["Scholarship holder"] > 0.5:
            extra.append("becados")
        names[int(c)] = base + (" — " + ", ".join(extra) if extra else "")
    return names


def main():
    plt.switch_backend("Agg")
    C.TF1_FIG.mkdir(parents=True, exist_ok=True)
    X, y, df = load_train()
    tab = choose_k(X)
    k = pick_k(tab)
    tab.to_csv(C.TF1_DIR / "clustering_seleccion_k.csv", index=False)
    clu = ProfileClusterer(k).fit(X)
    labels = clu.predict(X)
    prof = profile_table(X, df, labels)
    names = name_clusters(prof)
    prof.insert(0, "nombre", [names[int(c)] for c in prof.index])
    prof.to_csv(C.TF1_DIR / "clustering_perfiles.csv")
    pd.DataFrame({"row_id": df[C.ID_COL], "cluster": labels}).to_csv(C.TF1_DIR / "clustering_asignacion_train.csv", index=False)
    # Distribución de carreras por clúster (variable no usada para agrupar)
    ct = pd.crosstab(df["Course"], labels, normalize="columns").round(3)
    ct.to_csv(C.TF1_DIR / "clustering_course_por_cluster.csv")

    # PCA 2D solo para visualizar (no se usa para modelar)
    E = clu.embed(X)
    pca = PCA(n_components=2, random_state=C.SEED).fit(E)
    P = pca.transform(E)
    load = pd.DataFrame(pca.components_.T, index=clu.columns_, columns=["PC1", "PC2"])
    load.to_csv(C.TF1_DIR / "pca_cargas.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for c in range(k):
        m = labels == c
        axes[0].scatter(P[m, 0], P[m, 1], s=6, alpha=.5, label=f"{c}: {names[c]}")
    axes[0].set_title(f"K-Means (k={k}) en el plano PCA — var. explicada {pca.explained_variance_ratio_.sum():.0%}")
    axes[0].legend(fontsize=7, markerscale=3)
    sc = axes[1].scatter(P[:, 0], P[:, 1], c=y, s=6, alpha=.5, cmap="coolwarm")
    axes[1].set_title("Mismo plano coloreado por deserción real (1 = Dropout)")
    plt.colorbar(sc, ax=axes[1])
    for ax in axes:
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    fig.tight_layout(); fig.savefig(C.TF1_FIG / "clustering_pca.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(tab["k"], tab["silhouette"], "o-"); ax[0].axvline(k, ls="--", c="gray")
    ax[0].set_title("Silhouette por k (mayor = mejor separados)"); ax[0].set_xlabel("k")
    ax[1].plot(tab["k"], tab["inercia"], "o-"); ax[1].axvline(k, ls="--", c="gray")
    ax[1].set_title("Inercia (codo)"); ax[1].set_xlabel("k")
    fig.tight_layout(); fig.savefig(C.TF1_FIG / "clustering_eleccion_k.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    order = prof.sort_values("tasa_dropout").index
    ax.barh([f"{c}: {names[c]}" for c in order], prof.loc[order, "tasa_dropout"], color="#c0504d")
    ax.axvline(y.mean(), ls="--", c="gray", label=f"prevalencia train {y.mean():.0%}")
    ax.set_xlabel("Tasa de deserción"); ax.legend(); ax.set_title("Deserción por perfil (clúster)")
    fig.tight_layout(); fig.savefig(C.TF1_FIG / "clustering_dropout_por_cluster.png", dpi=130); plt.close(fig)

    meta = {"k": k, "nombres": names, "pca_varianza_explicada": pca.explained_variance_ratio_.tolist(),
            "silhouette_k": float(tab.set_index("k").loc[k, "silhouette"]),
            "estabilidad_ARI_k": float(tab.set_index("k").loc[k, "estabilidad_ARI"])}
    (C.TF1_DIR / "clustering.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(tab.round(3).to_string()); print(prof.round(2).T.to_string()); print(meta)
    return meta


def cluster_feature_experiment(base_name: str):
    """H: el perfil (clúster) aporta información que el modelo no extrae solo. Misma CV 5x5 pareada."""
    import mlflow
    from src.evaluation import cross_validate_oof, paired_bootstrap_diff
    from src.experiments import _mlflow_setup
    X, y, _ = load_train()
    k = json.loads((C.TF1_DIR / "clustering.json").read_text(encoding="utf-8"))["k"]
    folds, oof = cross_validate_oof(make_model_with_cluster(base_name, k), X, y)
    base_oof = pd.read_csv(C.TF1_DIR / "oof_predicciones.csv")[base_name].to_numpy()
    base_folds = pd.read_csv(C.TF1_DIR / "cv5x5_folds.csv").query("modelo == @base_name")["pr_auc"].to_numpy()
    d, lo, hi = paired_bootstrap_diff(y, oof, base_oof)
    fd = folds["pr_auc"].to_numpy() - base_folds
    res = {"base": base_name, "k": k, "pr_auc_con_cluster": float(folds["pr_auc"].mean()),
           "pr_auc_base": float(base_folds.mean()), "dif_oof": d, "ic95": [lo, hi],
           "dif_folds_media": float(fd.mean()), "dif_folds_sd": float(fd.std(ddof=1)),
           "folds_gana_cluster": int((fd > 0).sum()),
           "conclusion": "aporta" if lo > 0 and abs(fd.mean()) >= fd.std(ddof=1) else "no aporta (se descarta como variable)"}
    (C.TF1_DIR / "clustering_como_variable.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    _mlflow_setup()
    with mlflow.start_run(run_name=f"cv5x5_{base_name}+cluster"):
        mlflow.set_tags({"fase": "hipotesis_clustering", "modelo": f"{base_name}+cluster_k{k}"})
        mlflow.log_metrics({"pr_auc_mean": res["pr_auc_con_cluster"], "dif_vs_base": d, "ic95_lo": lo, "ic95_hi": hi})
    print(res)
    return res


if __name__ == "__main__":
    import sys
    if "--feature-test" in sys.argv:
        cluster_feature_experiment(sys.argv[sys.argv.index("--feature-test") + 1])
    else:
        main()
