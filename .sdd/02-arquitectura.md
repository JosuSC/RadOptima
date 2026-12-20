# Arquitectura

> **Estado:** propuesta v0. El stack se confirma en la decisión [D6](09-decisiones.md#d6).

## Principio central: un núcleo independiente del dataset

Todo el sistema trabaja sobre el contrato `Case` ([C1](03-contratos.md#c1-case)). Cada dataset entra por un **adaptador** que lo traduce a ese contrato. Así, la elección del dataset ([D2](09-decisiones.md#d2)) no bloquea el diseño ni el resto del código, y cambiar o añadir un dataset solo exige escribir un adaptador nuevo.

## Módulos y flujo de datos

```mermaid
flowchart LR
    subgraph Fuentes["Fuentes de datos (fuera de git)"]
        P["PortPy"]
        O["OpenKBP-Opt"]
        T["TROTS"]
    end
    P --> AD["data.adapters"]
    O --> AD
    T --> AD
    AD -->|"Case (C1)"| OPT["optimization"]
    AD -->|"Case (C1)"| EV["evaluation"]
    OPT -->|"Plan (C4)"| EV
    OPT --> ENV["env · PlanningEnv (C6)"]
    EV -->|"Evaluation (C5)"| ENV
    ENV <-->|"observación / acción"| AG["agents (C7)"]
    AG --> EXP["experiments"]
    ENV --> EXP
    EXP -->|"RunRecord (C8)"| REP["reporting"]
```

| Módulo | Responsabilidad | Contratos | Lo que no hace |
|---|---|---|---|
| `data.adapters` | Leer un dataset y producir `Case` | C1, C2 | Optimizar o evaluar |
| `optimization` | Resolver el problema interno para un θ dado | C3, C4 | Decidir θ |
| `evaluation` | Calcular el DVH, los criterios clínicos y la puntuación `S` | C2, C5 | Modificar planes |
| `env` | Ciclo «ajustar θ → reoptimizar → evaluar» con la API de Gymnasium | C6 | Contener lógica de agentes |
| `agents` | Políticas: plantilla, reglas, búsqueda bayesiana, imitación y refuerzo | C7 | Acceder directamente al dataset |
| `experiments` | Ejecutar configuraciones y registrar los resultados | C8 | Contener lógica de modelos |
| `reporting` | Tablas y figuras a partir de los registros | C8 | Recalcular resultados |

**Reglas de dependencia:**
- Las flechas del diagrama son las únicas dependencias permitidas.
- Ningún módulo importa de `experiments` ni de `reporting`.
- `agents` solo conoce `env` y los contratos.

## Estructura del repositorio (propuesta)

```text
RadOptima/
├── .sdd/                    especificación (esta carpeta)
├── .github/                 plantilla de PR y, más adelante, CI
├── src/radoptima/
│   ├── contracts/           tipos de C1–C8
│   ├── data/adapters/       un adaptador por dataset
│   ├── optimization/
│   ├── evaluation/
│   ├── env/
│   ├── agents/
│   ├── experiments/
│   └── reporting/
├── configs/                 configuraciones YAML de los experimentos
├── tests/                   tests unitarios, de contrato y de integración
├── notebooks/               solo exploración
├── scripts/                 descarga y verificación de datos
├── data/                    fuera de git (.gitignore)
└── results/                 fuera de git (.gitignore)
```

## Stack propuesto

| Necesidad | Propuesta | Motivo |
|---|---|---|
| Lenguaje | Python 3.11+ | Es el ecosistema de los datasets candidatos (PortPy, OpenKBP-Opt) y del aprendizaje automático |
| Cálculo numérico | NumPy y SciPy (matrices dispersas) | La matriz de influencia es grande y dispersa |
| Optimización interna | CVXPY con solvers libres (Clarabel, SCS) | Sin licencias comerciales; PortPy ya lo usa |
| Entorno de agentes | Gymnasium | API estándar para aprendizaje por refuerzo |
| Aprendizaje | PyTorch y scikit-learn | Redes neuronales y modelos clásicos |
| Búsqueda bayesiana | Por decidir (por ejemplo, Optuna) | — |
| Calidad | pytest, ruff, pre-commit y GitHub Actions | Tests, estilo e integración continua |
