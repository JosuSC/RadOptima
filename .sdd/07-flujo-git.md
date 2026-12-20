# Flujo de git

Decisión registrada en [ADR-002](09-decisiones.md#adr-002).

## Ramas

| Rama | Quién | Uso |
|---|---|---|
| `main` | Todo el equipo (solo lectura) | Rama estable. **Nunca** recibe commits directos, solo pull requests aprobados |
| `josue-feature` | Josué y Claude | Trabajo de Josué y de su asistente |
| La rama de cada compañero | Su dueño | Cada miembro crea y nombra la suya (hoy existe `ronald-feature`) |

**Reglas:**
- Cada quien trabaja **solo en su rama**: nadie hace commits en la rama de otro.
- Claude **nunca** hace push a `main` ni fusiona pull requests.

## Ciclo de trabajo

```mermaid
flowchart LR
    A["Actualizar la rama propia con main"] --> B["Trabajar y hacer commits"]
    B --> C["Push de la rama propia"]
    C --> D{"¿Todo funciona?"}
    D -->|No| B
    D -->|Sí| E["Abrir PR a main"]
    E --> F["Revisión de Josué"]
    F -->|Pide cambios| B
    F -->|Aprueba| G["Merge commit en main"]
    G --> A
```

1. **Antes de empezar**, actualizar la rama propia con lo último de `main`:

   ```bash
   git switch <mi-rama>
   git fetch origin
   git merge origin/main
   ```

2. **Trabajar** con commits pequeños (ver las [convenciones](06-buenas-practicas.md#commits)) y subir la rama propia con frecuencia:

   ```bash
   git push origin <mi-rama>
   ```

3. **Abrir el pull request** a `main` cuando el trabajo esté completo y funcionando, en `https://github.com/JosuSC/RadOptima/compare/main...<mi-rama>`. GitHub muestra la [plantilla](../.github/pull_request_template.md) con la checklist.

4. **Revisión:** solo Josué aprueba y fusiona los pull requests a `main`, también los de `josue-feature`. Si pide cambios, se hacen en la misma rama y el PR se actualiza solo.

5. **Integración** con **merge commit**, sin *squash* ni *rebase*. Las ramas personales duran mucho; con *squash*, los commits ya integrados volverían a aparecer en el siguiente PR.

6. **Después de cada merge**, todos actualizan su rama con `git merge origin/main` (paso 1).

## Qué no se hace

- ❌ Commits o push directos a `main`.
- ❌ `git push --force` sobre `main` o sobre ramas compartidas.
- ❌ `git rebase` de commits que ya se publicaron.
- ❌ Subir datos, resultados pesados o credenciales.

## Conflictos

- Se resuelven **en la rama propia** al hacer `git merge origin/main`, nunca en `main`.
- Si el conflicto toca código de otro compañero, se resuelve junto con él.

## Cumplimiento

La regla se cumple por acuerdo del equipo y con la plantilla de pull request; no hay protección de rama configurada en GitHub. Si el equipo quiere reforzarla, se registra un ADR nuevo.
