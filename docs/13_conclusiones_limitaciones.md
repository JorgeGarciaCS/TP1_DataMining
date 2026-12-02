# Conclusiones, limitaciones y trabajo futuro (TF1)

## ¿Qué puede concluirse?
1. **Es posible priorizar tutorías al cierre del 1.er semestre con información disponible en ese momento.** El modelo alcanza PR-AUC 0.862 ± 0.019 en
   CV 5x5 y **0.875** [0.841, 0.905] en un test nunca usado para decidir (azar = 0.32; regla de dominio "0 aprobadas" = 0.50).
   Con el umbral fijado detecta al **86 %** de los desertores alertando a 40 de cada 100 alumnos; ~7 de cada 10 alertas son desertores reales.
2. **El avance académico del 1.er semestre es la señal dominante**, seguida de la situación de pagos, la carrera y la edad. Coinciden SHAP,
   permutación y coeficientes.
3. **Modelos más complejos no mejoran de forma material.** Ni HGB ajustado con Optuna ni el ensamble superan a la logística por más que la
   variabilidad entre folds. Con estos datos, el techo de desempeño lo pone la información disponible, no el algoritmo.
4. **Muchas "falsas alarmas" no son alumnos sin problemas:** el 59 % de los FP son *Enrolled* (siguen matriculados sin graduarse a tiempo).
5. **Las probabilidades están calibradas** (Brier 0.097 en test): pueden comunicarse como riesgo, no solo como ranking.

## ¿Qué NO puede concluirse?
- **Causalidad.** Que los becados deserten menos no implica que otorgar becas reduzca la deserción; que el desempleo tenga peso no implica que
  la macroeconomía cause abandono (las variables macro solo identifican 10 cohortes).
- **Que el modelo detecte todo tipo de deserción.** En el perfil "avance completo" (61 % de los alumnos) pierde a la mitad de los desertores
  (FNR 50 % OOF, 47 % test). No sirve para abandonos de buenos alumnos por causas posteriores o externas.
- **Que funcione en otra universidad** (p. ej. UPC): datos de un politécnico portugués (2008-2019), otra escala de notas, otra malla y otro contexto.
- **Que sea justo entre grupos.** El FNR/FPR difiere por sexo, beca y edad, en parte por prevalencias distintas; no se evaluaron criterios formales de equidad.

## Limitaciones de los datos
- Una sola institución, 4 424 alumnos, 10 cohortes; sin variables de asistencia, uso del aula virtual, trabajo o motivación.
- Fecha de registro no documentada para pagos/deuda/beca: posible fuga prospectiva (ablación: −0.038 PR-AUC sin ellas).
- Objetivo binario: *Enrolled* (dificultad sin abandono) se trata como éxito; parte del error proviene de esa definición.
- Códigos categóricos (carrera, ocupación de padres) específicos del sistema portugués.

## Limitaciones del modelo
- Lineal: interacciones solo implícitas (el HGB, que sí las captura, no fue mejor).
- Umbral único para todos los perfiles: maximiza recall global a costa de muchas alertas en el perfil de alto riesgo y pocas en el de bajo.
- SHAP con masker independiente puede evaluar combinaciones irreales entre variables correlacionadas del 1.er semestre.
- El test se evaluó dos veces (TP1 y TF1): ninguna decisión se tomó con él, pero ya no es estrictamente "virgen".

## Riesgos de usarlo fuera del contexto analizado
- **Cambio de distribución:** nuevas cohortes con valores macro o carreras no vistas → extrapolación; reentrenar y re-validar por cohorte.
- **Profecía autocumplida / estigmatización:** etiquetar como "alto riesgo" puede afectar el trato al alumno. Usar solo para ofrecer apoyo, nunca para sanciones, admisión o becas.
- **Sesgo por atributos sensibles** (sexo, edad, nacionalidad): monitorear FNR/FPR por grupo y considerar excluirlos si la institución lo exige.
- **Automatización excesiva:** la decisión debe quedar en un tutor; la app muestra explicación y advertencias para apoyar, no reemplazar, ese juicio.
- **Privacidad:** datos personales y académicos; la app no almacena nada, pero un despliegue real requiere autenticación y cumplimiento de la Ley 29733 (Perú).

## Trabajo futuro razonable
1. Nuevas fuentes para el perfil "avance completo": asistencia, actividad en el LMS, encuestas de bienestar a mitad de semestre.
2. Umbrales o protocolos diferenciados por perfil, y un modelo multiclase o de supervivencia (cuándo abandona).
3. Validación temporal (entrenar con cohortes antiguas y evaluar en las recientes) y monitoreo de deriva.
4. Evaluación formal de equidad (igualdad de oportunidades) y de calibración por grupo.
5. Piloto con datos de una universidad peruana, reentrenando con el mismo pipeline.
