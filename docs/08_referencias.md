# Referencias y Bibliografía

Este documento centraliza todas las referencias citadas en el proyecto. Solo las marcadas como "Verificada" se usan para justificar decisiones.

| ID | Referencia completa | DOI / URL | Estado | Fecha de verificación | Dónde se usa | Qué afirmación respalda |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| REF-01 | Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). Predict Students' Dropout and Academic Success [Dataset]. UCI Machine Learning Repository. | [https://doi.org/10.24432/C5MC89](https://doi.org/10.24432/C5MC89) | Verificada | 05/10/2026 | `docs/03_problema_y_dataset.md` | Origen y autoría del dataset seleccionado (Candidato 1). |
| REF-02 | Kapoor, S., Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns 4(9):100804. | [https://doi.org/10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) | Verificada | 05/10/2026 | `docs/09_registro_decisiones.md` (ADR-01) | La inclusión de variables no disponibles temporalmente (2nd sem) causa leakage. |
| REF-03 | Gebru, T. et al. (2021). Datasheets for Datasets. Commun. ACM 64(12):86–92. | [arXiv:1803.09010](https://arxiv.org/abs/1803.09010) | Verificada | 05/10/2026 | `docs/03_problema_y_dataset.md` | Estructura para documentar motivación, composición y riesgos de un dataset. |
| REF-04 | Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830. | [JMLR 12](http://jmlr.org/papers/v12/pedregosa11a.html) | Verificada | 05/10/2026 | `docs/01_mapa_herramientas_curso.md` | Uso de herramientas Pipeline, ColumnTransformer, validación cruzada. |
| REF-05 | Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD '19. | [https://doi.org/10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701) | Verificada | 30/11/2026 | `src/experiments.py`, ADR-10 | Búsqueda bayesiana (TPE) de hiperparámetros. |
| REF-06 | Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS 30. | [arXiv:1705.07874](https://arxiv.org/abs/1705.07874) | Verificada | 30/11/2026 | `src/interpret.py`, ADR-15 | Valores SHAP: aditividad y explicaciones locales/globales. |
