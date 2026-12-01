# Guion de la exposición del TF1 (12 minutos, demo incluida)

**Lo que pide el enunciado (sección 5.4):** 12 minutos por grupo con la demostración funcional **dentro** de ese tiempo, luego hasta 5 minutos de preguntas. Todos los integrantes deben intervenir. Hay que mostrar la evolución respecto al TP1, la evidencia experimental, la interpretación, el análisis de errores y la solución funcionando. No conviene mostrar bloques grandes de código y hay que tener un plan B si la demo depende de internet.
**No se pide video.** Si el docente lo pidiera, este mismo guion sirve como narración: grabar la presentación en modo Present y la demo en vivo.

| Bloque | Diapositivas | Quién | Tiempo | Acumulado |
|---|---|---|---|---|
| Problema y evolución | 1-4 | **Jorge** | 2:30 | 2:30 |
| Experimentos, umbral, perfiles e interpretación | 5-9 | **Jose** | 3:45 | 6:15 |
| Errores, test, arquitectura y demo | 10-13 | **Aldair** | 4:05 | 10:20 |
| Herramientas, conclusiones y cierre | 14-16 | **Piero** (o Jorge si Piero no está en el grupo) | 1:40 | 12:00 |

Convenciones: **[CLIC]** = avanzar o revelar un punto · *(cursiva)* = qué se hace en pantalla · el texto normal es lo que se dice. No hace falta decirlo palabra por palabra; lo importante son las ideas y las cifras.

---

## Jorge — Diapositivas 1 a 4 (2:30)

### 1 · Portada (0:15)
Buenas noches. Somos Jorge, Jose y Aldair *(y Piero)*. Nuestro proyecto responde una pregunta concreta: con lo que una universidad sabe al cierre del primer semestre, ¿podemos saber a quién priorizar para una tutoría antes de que abandone?

**[CLIC]**

### 2 · El problema (0:50)
La unidad de análisis es el estudiante y el momento de predicción es el cierre del primer semestre. Es una clasificación binaria: *Dropout* contra los que siguen matriculados o se gradúan.
Usamos el dataset de UCI de 4 424 estudiantes de un politécnico de Portugal, con licencia CC BY 4.0. El 32 % deserta, así que un modelo al azar tendría un PR-AUC de 0.32. Esa es la línea base.
El criterio de utilidad lo fijamos en el TP1, antes de modelar: detectar al menos al 85 % de los desertores con la mayor precisión posible y ganarle a una regla simple, "si no aprobó ninguna unidad, va a desertar".

**[CLIC]**

### 3 · Diseño anti-fuga (0:40)
Antes de los resultados, cómo nos aseguramos de que sean honestos. Primero, quitamos las seis variables del segundo semestre, porque no existen cuando queremos predecir. Segundo, separamos un test de 885 alumnos y lo congelamos con un hash. Tercero, todo el modelamiento se hizo con validación cruzada 5x5 y pipelines que se ajustan solo dentro de cada fold. Cuarto, el test se evalúa una sola vez por etapa, y el script se niega a hacerlo de nuevo.
En resumen: ninguna decisión del TF1 usó el test.

**[CLIC]**

### 4 · Evolución TP1 → TF1 (0:45)
Qué cambió desde el TP1. Primero, corregimos: dos notebooks del TP1 no se podían volver a ejecutar, y en el TP1 dijimos que había alumnos que "rendían y sacaban cero". Revisando los datos, una nota de cero significa que no aprobó ninguna unidad: la nota no está definida.
Segundo, medimos mejor: búsqueda con Optuna, comparación pareada y todo registrado en MLflow.
Tercero, lo volvimos usable: interpretabilidad, análisis de errores, una app y una API.
Siendo honestos, la métrica casi no cambió: en test pasamos de 0.873 a 0.875. La evolución está en la evidencia, en entender los errores y en la herramienta. Jose explica la experimentación.

**[CLIC]**

---

## Jose — Diapositivas 5 a 9 (3:45)

### 5 · Experimentación (0:50)
Probamos 80 configuraciones con Optuna: 40 de una regresión logística elastic-net y 40 de gradient boosting. La búsqueda se hizo en una validación cruzada interna con otra semilla. Después comparamos todos los modelos en los mismos 25 folds del TP1, para que la comparación sea pareada.
*(Señalar el gráfico)* Todos superan con amplitud a la regla de dominio, que se queda en 0.50.
**[CLIC]** Pero entre ellos las diferencias son menores que la variabilidad entre folds, que es de casi dos puntos.

**[CLIC]**

### 6 · Selección y umbral (0:50)
Entonces, ¿cuál elegimos? Desde el TP1 teníamos una regla escrita: un modelo más complejo solo reemplaza al simple si su ventaja supera la variabilidad entre folds. El ensamble fue el mejor en promedio, pero solo por 0.004, con una desviación de 0.004. No cumple la regla, así que nos quedamos con la logística elastic-net: más simple, mejor calibrada y más fácil de explicar.
*(Señalar el panel que se mueve solo)* Aquí se ve el dilema del umbral: si lo subimos, ganamos precisión pero perdemos desertores. Elegimos 0.241, que detecta el 85 % de los desertores con la mayor precisión posible. Son unas 40 alertas por cada 100 alumnos.

**[CLIC]**

### 7 · Perfiles con K-Means y PCA (0:45)
Como técnica de la segunda mitad del curso usamos K-Means sobre variables de perfil. Elegimos k igual a 3 porque tuvo la mejor silhouette y era estable entre semillas. El PCA es solo para visualizar.
Salen tres perfiles: *sin avance académico*, con 78 % de deserción; *mayores con avance completo*, 30 %; y *jóvenes con avance completo*, 14 %.
**[CLIC]** Probamos agregar el perfil como variable y no aportó nada, así que lo descartamos. Pero nos sirvió para lo más importante: entender dónde falla el modelo, que es lo que mostrará Aldair.

**[CLIC]**

### 8 · Interpretabilidad (0:50)
¿Qué mira el modelo? Usamos SHAP y lo contrastamos con importancia por permutación; los dos coinciden. Lo que más pesa, por lejos, son las unidades aprobadas en el primer semestre. Después vienen la pensión al día, las unidades inscritas, la carrera y la nota.
Hay que leerlo con cuidado. Las unidades inscritas suben el riesgo solo a igualdad de aprobadas, porque eso significa aprobar una fracción menor. El desempleo parece importante, pero tiene solo diez valores, uno por cohorte: es un efecto de cohorte. Y nada de esto es causal.

**[CLIC]**

### 9 · Tres casos (0:30)
Tres alumnos reales del test. El primero tiene la pensión atrasada, cero aprobadas y deudas: el modelo acierta y razona como lo haría un tutor. El segundo aprobó 12 de 12 unidades y aun así desertó: nada en sus datos lo anticipaba. El tercero tiene 53 años y aprobó 2 de 11; el modelo lo alertó, pero terminó graduándose. Aldair profundiza en los errores.

**[CLIC]**

---

## Aldair — Diapositivas 10 a 13 (4:05)

### 10 · Análisis de errores (1:00)
¿Dónde falla el modelo? *(Señalar el gráfico)* En el perfil de alumnos con avance completo, que es el 61 % del total, se le escapa la mitad de los desertores. En el perfil sin avance académico casi no se le escapa nadie.
**[CLIC]** Esto es evidencia: el 52 % de los desertores no detectados aprobó todo el primer semestre y el 99 % pagaba al día.
**[CLIC]** Lo que no podemos verificar es por qué se fueron. Nuestra hipótesis son causas posteriores, como dinero, traslado o trabajo, pero es especulación.
**[CLIC]** Y las falsas alarmas: el 59 % son alumnos que no se graduaron a tiempo. Tienen dificultades reales, así que para una tutoría no son alertas perdidas.

**[CLIC]**

### 11 · Resultado en test (0:45)
El resultado final en el test congelado: PR-AUC de 0.875, contra 0.32 del azar. En lenguaje operativo: de cada 100 alumnos alertamos a 40, encontramos a 86 de cada 100 desertores, y 7 de cada 10 alertas son desertores reales. Además, las probabilidades están calibradas.
El resultado cae dentro de lo que esperábamos por la validación cruzada, así que no hay sobreajuste.

**[CLIC]**

### 12 · Arquitectura (0:20)
La arquitectura es simple. Un solo pipeline serializado, que es el mismo que evaluamos, lo usan tanto la app como la API, a través de una capa de inferencia común. Tenemos un test automático que verifica que la app da exactamente las mismas probabilidades.

**[CLIC]**

### 13 · Demo (2:00)
*(Cambiar a la app ya abierta en http://localhost:8501. Abrirla antes de que empiece la exposición.)*

1. **Formulario (0:45).** *(Pestaña "Evaluar un estudiante". Poner "Unidades aprobadas" en 2 y dejar 6 inscritas. Clic en "Calcular riesgo".)*
   Un alumno de Enfermería, de 20 años, que aprobó 2 de 6 unidades. El modelo da un 63 %, riesgo alto, y sugiere contactarlo.
2. **Explicación (0:30).** *(Bajar al gráfico.)* Lo que más empuja el riesgo es haber aprobado solo dos unidades; tener la pensión al día lo baja.
3. **Lote (0:35).** *(Pestaña "Evaluar un lote", botón "usar el CSV de ejemplo".)* Así lo usaría bienestar estudiantil con toda una lista: 25 alumnos, 12 alertas, ordenados por riesgo y descargables.
4. **API (0:10, opcional).** *(Abrir http://localhost:8000/docs.)* El mismo modelo está disponible como servicio para integrarlo con otros sistemas.

**Plan B:** la app funciona sin internet. Si algo falla, volver a la diapositiva 13 y narrar las capturas, o abrir `notebooks/08`.

*(Volver a las diapositivas.)* **[CLIC]**

---

## Piero (o Jorge) — Diapositivas 14 a 16 (1:40)

### 14 · Herramientas (0:30)
Cada herramienta resuelve una necesidad concreta. Los pipelines evitan la fuga de datos. Optuna, porque el boosting tenía siete hiperparámetros. MLflow guarda todo en un solo archivo y funciona sin conexión. K-Means da perfiles estables. SHAP explica en las variables originales. Y Streamlit con FastAPI permite una demo sin internet y un servicio. Las alternativas están en la matriz del repositorio.

**[CLIC]**

### 15 · Conclusiones (0:50)
Sí podemos concluir que es posible priorizar tutorías al cierre del primer semestre: detectamos al 86 % de los desertores con 40 alertas por cada 100 alumnos. También, que el techo lo pone la información disponible, no el algoritmo.
No podemos concluir causalidad, ni que el modelo detecte abandonos de buenos alumnos, ni que funcione en otra universidad sin reentrenarlo.
**[CLIC]** Usarlo fuera de contexto tiene riesgos: nuevas cohortes, estigmatizar al alumno "de riesgo" y errores distintos por sexo o edad. Por eso debe servir solo para ofrecer apoyo, nunca para sancionar.
**[CLIC]** Como trabajo futuro: datos de asistencia y del aula virtual, umbrales por perfil, validación por cohorte y un piloto con datos peruanos.

**[CLIC]**

### 16 · Uso de IA y cierre (0:20)
Usamos IA para escribir parte del código y los borradores; las reglas de decisión, la verificación de cada cifra y la defensa son nuestras. Todo se puede reproducir con tres comandos. Gracias, quedamos atentos a sus preguntas.

---

## Preguntas (hasta 5 minutos)
- Respuestas preparadas en `docs/11_preguntas_defensa.md` (TP1 y TF1). Cualquier integrante debe poder responder cualquiera.
- Las más probables: ¿por qué no eligieron el ensamble si tenía mejor métrica? (T1) · ¿por qué evaluaron el test dos veces? (T4) · ¿para qué sirvió el clustering? (T5) · ¿cuál es el error más importante? (T7) · ¿hay fuga con las variables de pago? (pregunta 6 del TP1).
- Si no saben algo, digan qué evidencia lo respondería, en lugar de inventarlo.

## Checklist del día
- [ ] App abierta en el navegador y la API levantada (`uvicorn api.main:app --port 8000`) **antes** de empezar.
- [ ] Presentación abierta en modo Present desde el enlace de Slides, con la versión PDF como respaldo.
- [ ] Cronómetro: Jorge termina en 2:30, Jose en 6:15 y Aldair en 10:20.
- [ ] Laptop cargada; no depender del wifi.
