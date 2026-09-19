# Proyecto 4 — Analista de datos multi-agente con sandbox

Un agente que recibe un **CSV** y una **pregunta en lenguaje natural**, y responde
planificando un análisis, **escribiendo código Python**, **ejecutándolo en un sandbox
Docker aislado** y redactando un informe con sus figuras. Si el código falla, el agente
**lee el error y se corrige** hasta un tope de intentos.

El valor de este proyecto no está en "que un LLM escriba pandas" (eso es fácil), sino en
las propiedades de **producción**: aislamiento de la ejecución, recuperación de errores,
observabilidad y la opción de meter a un humano en el bucle.

## Arquitectura

```
            +-----------------------------------------------------------+
            |                      LangGraph                            |
  CSV  -->  | prepare -> plan -> generate_code -> execute --ok--> report|--> Informe
  pregunta  |                         ^               |                 |    + figuras
            |                         +----error------+                 |
            +-----------------------------------------------------------+
                                        |
                                        v
                         +-------------------------------+
                         |   Sandbox Docker (efímero)    |
                         |  - sin red                    |
                         |  - límites CPU/memoria        |
                         |  - datos read-only            |
                         |  - usuario sin privilegios    |
                         +-------------------------------+
```

- **`src/graph.py`** — el grafo de estados (plan → código → ejecución → observación → informe)
  con la arista condicional de recuperación de errores y un tope de iteraciones.
- **`src/sandbox.py`** — ejecuta el código en un contenedor aislado y captura stdout, stderr y PNGs.
- **`src/state.py`** — el estado tipado, incluyendo el `history` de intentos (clave para depurar/recuperar).
- **`src/prompts.py`** — los cuatro roles: planificador, programador, reparador, redactor.
- **`src/llm.py`** — abstracción LLM (Gemini | Ollama), reutilizada del Proyecto 1.
- **`src/run.py`** — CLI; con `--approve` activa el **human-in-the-loop**.
- **`app.py`** — demo Gradio.

## Decisiones de ingeniería

| Decisión | Por qué |
|---|---|
| Sandbox Docker (no `exec`/`subprocess` directo) | Ejecutar código de un LLM es la mayor superficie de riesgo. Aislamos red, CPU, memoria y FS. |
| `network_disabled=True` + datos read-only | El código no puede exfiltrar datos ni corromper el dataset original. |
| Bucle de auto-corrección con tope | Recuperarse de errores es lo que diferencia a un agente útil; el tope evita bucles infinitos. |
| `history` completo en el estado | Permite depurar, observar y alimentar el prompt de reparación con el error real. |
| Human-in-the-loop opcional (`interrupt_before`) | En datos sensibles, una persona aprueba el código antes de ejecutarlo. |
| Vista previa en host con stdlib (sin pandas) | El host solo inspecciona el CSV del usuario; todo el cómputo del LLM vive en el sandbox. |

## Puesta en marcha (local)

Requisitos: Docker Desktop activo (WSL2), Python 3.11, una `GEMINI_API_KEY` gratuita
de [Google AI Studio](https://aistudio.google.com/apikey) (o `LLM_PROVIDER=ollama`).

```bash
cp .env.example .env          # y rellena GEMINI_API_KEY

# 1) Imagen del sandbox (una vez)
docker build -t data-analyst-sandbox:latest ./sandbox

# 2) Entorno de la app
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt

# 3a) CLI
python -m src.run --data samples/sales.csv --question "¿Qué categoría genera más ingresos y cómo evoluciona por mes?"

# 3b) CLI con aprobación humana del código antes de ejecutarlo
python -m src.run --data samples/sales.csv --question "..." --approve

# 3c) Demo web
python app.py    # http://localhost:7860
```

> **Permisos en `/out`**: el sandbox corre como uid 1000 y escribe figuras en `runs/<id>/out`.
> En WSL2 tu usuario suele ser uid 1000, así que funciona. Si ves errores de permisos,
> ajusta los permisos de `runs/` o elimina temporalmente el flag `user=` en `sandbox.py`.

## Evaluación

M�tricas con sentido para un agente (no solo "¿acertó?"):
- **Tasa de éxito**: % de preguntas que terminan con informe válido.
- **Iteraciones medias**: cuántos intentos necesita (mide la calidad del primer disparo).
- **Tasa de recuperación**: de las ejecuciones que fallan al primer intento, % que acaba bien.

Estas métricas se leen directamente del `history` del estado y, si activas Langfuse,
quedan registradas por traza.

## Despliegue

Ver [`deploy/deploy.md`](deploy/deploy.md). Resumen: la demo es local; en producción se
**separa la UI del ejecutor**, y el ejecutor usa un runtime reforzado (gVisor/Kata) o
Cloud Run Jobs — nunca el socket Docker expuesto a internet.

## Aviso sobre versiones
LangGraph evoluciona rápido (API de checkpointers, `interrupt`). Si una importación falla,
revisa la versión instalada frente a la documentación vigente y ajusta el pin en `requirements.txt`.
