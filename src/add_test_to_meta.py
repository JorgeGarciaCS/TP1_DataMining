"""Copia el resumen de la evaluación de test del TF1 a los metadatos del modelo (para la app/API)."""
import json

from src import config as C
from src.inference import POINTER

info = json.loads(POINTER.read_text(encoding="utf-8"))
log = json.loads(C.TEST_LOG_TF1.read_text(encoding="utf-8"))
mp = C.MODELS_DIR / info["meta"]
meta = json.loads(mp.read_text(encoding="utf-8"))
r, op = log["resultados"], log["resultados"]["punto_operacion"]
meta["test"] = {"pr_auc": r["pr_auc"], "roc_auc": r["roc_auc"], "brier": r["brier"], "recall": op["recall"],
                "precision": op["precision"], "fuente": "reports/test_evaluation_log_tf1.json"}
mp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
print("meta actualizado:", mp.name)
