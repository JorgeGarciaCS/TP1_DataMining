"""Orquestador del Trabajo Final: reproduce TODO el TF1 en orden desde train.csv.

    python -m src.run_tf1            # ~15 min en una laptop (Optuna 80 trials + CV 5x5)
    python -m src.run_tf1 --skip-tune   # reutiliza models/best_params_tf1.json

Orden: Optuna (CV interna) -> comparación 5x5 + selección -> clustering (+hipótesis como variable)
-> modelo final v1.0-tf1 -> evaluación única del test TF1 (si no existe el registro) ->
interpretabilidad -> análisis de errores -> notebooks ejecutados.
"""
import argparse
import json
import subprocess
import sys

from src import config as C


def sh(*args):
    print("\n$", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True, cwd=C.ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tune", action="store_true")
    ap.add_argument("--skip-notebooks", action="store_true")
    a = ap.parse_args()
    sh("src.experiments", *([] if a.skip_tune else ["--tune"]), "--compare")
    sh("src.clustering")
    chosen = json.loads((C.TF1_DIR / "experimentos.json").read_text(encoding="utf-8"))["modelo_elegido"]
    sh("src.clustering", "--feature-test", chosen)
    sh("src.train_final")
    if C.TEST_LOG_TF1.exists():
        sh("src.evaluate_test", "--verify", "--stage", "tf1")   # no reevalúa: verifica que reproduce
    else:
        sh("src.evaluate_test", "--model", chosen, "--stage", "tf1")
    sh("src.add_test_to_meta")
    sh("src.interpret")
    sh("src.error_analysis")
    sh("src.contexto_app")   # copia cifras ya calculadas a models/contexto_app.json (lo lee la app)
    if not a.skip_notebooks:
        sh("src.generate_notebooks")


if __name__ == "__main__":
    main()
