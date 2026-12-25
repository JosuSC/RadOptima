# Tareas

La lista de tareas es **una sola** y está en [`docs/Tareas.md`](../docs/Tareas.md): orden, estado, dependencias y responsable de cada una. Este documento solo recoge las reglas para mantenerla.

## Reglas

- Cada pull request cita su tarea (`T-xxx`) y actualiza su estado en la lista.
- Una tarea se puede empezar cuando están hechas todas las de su columna «Espera a».
- Quien toma una tarea se pone como responsable y la marca `en curso`.
- Una tarea nueva recibe el siguiente ID libre; los IDs no se reutilizan.
- Las tareas grandes se dividen, y cada subtarea recibe su propio ID.

## Si vamos con retraso

El 5 de enero se comprueba si la línea base está entrenada y evaluada en validación (T-016). Si no, se recorta en este orden, para llegar siempre con un proyecto completo:

1. Bagging y las combinaciones de métodos.
2. El tamaño del ensemble (T-021): 3 redes.
3. Las perturbaciones de las pruebas fuera de distribución (T-022): un solo tipo, o ninguna; el AUROC se mantiene.

No se recorta la línea base, los tres métodos de incertidumbre, la recalibración, las métricas de calidad de la incertidumbre, la evaluación en test ni el informe.
