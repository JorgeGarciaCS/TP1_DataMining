# Preguntas de Defensa (TP1)

**1. ¿Por qué excluyeron el 2.º semestre si eso baja las métricas?**
Porque el objetivo del proyecto es predecir el abandono *a tiempo* para intervenir. Si esperamos a que termine el 2.º semestre para evaluar, el alumno ya desertó o se consolidó, haciendo que la predicción sea inútil operativamente (Data Leakage temporal).

**2. ¿Por qué eligieron un problema binario si el dataset original es multiclase (Dropout, Enrolled, Graduate)?**
Para la universidad, la prioridad operativa es evitar la deserción ("Dropout"). Agrupar "Enrolled" y "Graduate" en la clase negativa permite concentrar el costo de los falsos positivos y falsos negativos exclusivamente en los alumnos en riesgo de abandonar, simplificando la intervención.

**3. ¿Por qué conservar los ceros en las notas del 1.er semestre? ¿No ensucian el promedio?**
Un "0" en este dataset generalmente significa que el alumno no tomó o no aprobó ninguna evaluación, lo cual es una señal de comportamiento, no una medición de conocimiento. Para evitar que los modelos lineales interpreten el "0" como una nota continua baja (lo que introduciría un sesgo numérico), lo reemplazamos por `NaN` y creamos variables indicadoras booleanas (ej. `sin_evaluaciones_1s`).

**4. ¿El modelo de Machine Learning mejora de verdad frente a la regla de "aprobadas = 0"?**
Sí. De acuerdo a la validación cruzada, la regresión logística superó significativamente a la regla estática. La regla de "aprobadas = 0" detecta de forma trivial a los que nunca asisten, pero el modelo logra identificar el abandono en alumnos que *sí* asistieron y tienen notas, utilizando su contexto socioeconómico. El incremento en PR-AUC es de +0.358 puntos en OOF (de 0.504 a 0.861) con significancia estadística (intervalo bootstrap `[0.335, 0.379]` excluye el 0).

**5. ¿Por qué el PR-AUC es la métrica principal y por qué es creíble?**
El dataset está desbalanceado (32% de prevalencia de Dropout). ROC-AUC infla el rendimiento porque premia los verdaderos negativos (alumnos que se gradúan y el modelo acierta), que son la mayoría. PR-AUC se enfoca en la clase minoritaria, penalizando fuertemente los Falsos Positivos entre las alertas levantadas. Es creíble porque se reporta la media de una validación cruzada 5x5 anidada y el intervalo Bootstrap sobre OOF, no un simple hold-out.

**6. ¿Qué pasa con las variables financieras (Debtor, Tuition up to date)? ¿No hay leakage?**
Existe un **riesgo prospectivo** (Kapoor & Narayanan, 2023) dado que el diccionario original de UCI no especifica si el estado de deudor es al inicio o al final de la carrera. Como mitigación, incluimos una ablación: al quitar las financieras, el modelo LogReg pierde ~0.038 puntos de PR-AUC (IC95 `[0.029, 0.048]`), lo que indica que, aunque ayudan, el modelo retiene capacidad predictiva sin ellas.

**7. ¿Por qué eligieron el umbral 0.242?**
El umbral no se fijó en 0.5. Se calibró utilizando las predicciones Out-of-Fold (validación) para garantizar capturar al menos al 85% de los potenciales abandonos (Recall objetivo). Un umbral de 0.242 maximiza la precisión sujeta a esa restricción operativa.

**8. ¿Qué riesgos éticos tiene usar este modelo en la vida real?**
El modelo utiliza atributos demográficos sensibles (nacionalidad, edad, becas). El análisis de segmentos en OOF mostró que la tasa de falsos positivos (FPR) varía entre grupos. Podría generar un perfilado injusto, sometiendo a tutorías obligatorias a alumnos internacionales o mayores solo por su demografía.

**9. ¿Qué hace falta para que funcione en *nuestra* universidad (UPC)?**
No es transferible directamente. Entrenamos con datos de un Instituto Politécnico en Portugal (2008-2019) con otra malla curricular, sistema de calificaciones, inflación y PBI. Para aplicarlo en la UPC se requiere un pipeline de reentrenamiento completo con datos históricos propios, utilizando este mismo código como motor (pipeline MLOps).

**10. ¿Por qué la Regresión Logística le ganó al Random Forest?**
Al tener muchas variables categóricas de alta cardinalidad aplicadas con OneHotEncoding, el espacio de features es ralo (sparse). La regresión logística (con regularización fuerte) es altamente eficiente y robusta en este régimen, mientras que el Random Forest puede sufrir sobreajuste o dilución al seleccionar cortes en variables dispersas.

**11. Al final del semestre, ¿cuántas "falsas alarmas" generará el sistema?**
Con las métricas de test, de cada 100 estudiantes evaluados, el sistema levanta aproximadamente 40 alertas. Dado que la precisión es de 68.6%, alrededor de 12-13 de esas 40 alertas serán estudiantes que en realidad no iban a abandonar (falsos positivos). La universidad debe definir si tiene presupuesto para asistir a estos 13 alumnos "extra".

**12. ¿Por qué afirman que los folds "subestiman la incertidumbre"?**
Basado en Varoquaux (2018), calcular la desviación estándar entre los resultados de los K folds asume independencia entre ellos, pero sus conjuntos de entrenamiento están altísimamente solapados (correlacionados). Para decisiones comparativas formales (saber si un modelo le gana a otro), usamos diferencias pareadas evaluadas mediante Bootstrap.

---

# Preguntas de Defensa (TF1)

**T1. Si el ensamble tuvo mayor PR-AUC, ¿por qué no lo eligieron?**
Porque la regla de selección (ADR-08) se fijó antes de ver resultados: un modelo más complejo solo desplaza a uno más simple si la diferencia
supera la variabilidad entre folds. El ensamble ganó por +0.004 por fold con sd 0.004; la sd del PR-AUC entre folds es 0.018. Ganar 0.5 puntos
no compensa perder simplicidad, calibración y explicaciones rápidas en la app. Elegir el mayor promedio sería sobreajustar a la validación.

**T2. ¿Optuna sirvió de algo si la métrica casi no cambió?**
Sí: es evidencia de que no hay mejoras fáciles por hiperparámetros (la logística llega a su meseta en ~10 trials, HGB en ~25). Además produjo un
modelo más parsimonioso (elastic-net anula 17 de 102 coeficientes). Un resultado nulo bien medido también es un resultado.

**T3. ¿No hay fuga al buscar hiperparámetros con los mismos datos con los que comparan?**
Mitigada: la búsqueda usa una CV interna con otra semilla y la comparación usa la CV 5x5 del TP1; el test no participa. Queda un optimismo residual
pequeño (mismos alumnos); por eso confirmamos en test: 0.875, dentro del rango de la CV (0.862 ± 0.019).

**T4. ¿Por qué evaluaron el test dos veces?**
Una por etapa, con modelo y umbral fijados antes. Ninguna decisión del TF1 usó el test. Ambos registros están separados y se verifican bit a bit (`--verify`).

**T5. ¿Por qué K-Means y no otra técnica? ¿Para qué sirvió?**
Necesitábamos pocos perfiles estables y legibles: k = 3 tiene la mejor silhouette (0.227) y ARI 0.99 entre semillas. Sirvió para descubrir que el modelo
pierde al 50 % de los desertores del perfil "avance completo" y para describir al alumno en la app. Como variable del modelo no aportó (lo probamos y lo descartamos).

**T6. ¿Qué dice SHAP y cuánto se puede confiar?**
Domina el número de unidades aprobadas, luego pensión al día, inscritas, carrera y nota. Coincide con la permutación (Spearman 0.86). Precauciones:
variables del 1S correlacionadas se reparten el crédito; "inscritas" sube el riesgo solo a igualdad de aprobadas; el desempleo es un efecto cohorte (10 valores).

**T7. ¿Cuál es el error más importante del modelo?**
Los desertores con buen 1.er semestre: 52 % de los FN aprobó todo y 99 % tenía la pensión al día. Nada en los datos anticipa su salida. Es un límite de la información.

**T8. ¿Los falsos positivos son un problema?**
Menos de lo que parece: el 59 % son alumnos *Enrolled* (no se graduaron a tiempo). Para una tutoría preventiva, alertarlos tiene sentido.

**T9. ¿Qué pasa si la demo falla?**
La app corre 100 % offline (no depende de la API ni de internet). Plan B: notebook 08, que usa la misma capa de inferencia, y capturas en la presentación.

**T10. ¿Cómo sabemos que la app usa el mismo modelo que evaluaron?**
La app carga el `.joblib` cuyo hash está en el registro de test; un test (`test_same_result_as_serialized_pipeline`) compara sus probabilidades con las del pipeline.
