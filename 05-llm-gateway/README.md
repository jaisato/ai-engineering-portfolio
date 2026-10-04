# Proyecto 5 — Gateway LLM multi-proveedor

Una **API unificada** delante de varios proveedores de LLM (Gemini, Ollama local y,
opcionalmente, cualquiera vía LiteLLM) que añade lo que un equipo necesita para usar
LLMs en serio: **routing inteligente**, **caché semántica**, **resiliencia**
(reintentos + circuit breaker + respaldo), **observabilidad** y una **puerta de
calidad** (evaluación con un modelo juez) que se lanza a mano antes de desplegar.

Este proyecto es el "tejado" que conecta el resto del portfolio: reutiliza la
abstracción de proveedores del Proyecto 1 y puede usar el **SLM afinado del Proyecto 2**
como clasificador del router.

## Qué resuelve (y por qué importa)

| Capacidad | Problema que evita | Dónde |
|---|---|---|
| **Routing** barato/fuerte (o vía SLM) | Pagar el modelo caro para tareas triviales | `src/router.py` |
| **Caché semántica** | Re-pagar respuestas a preguntas casi idénticas | `src/cache.py` |
| **Reintentos + circuit breaker + respaldo** | Caídas y 429 del proveedor tumban tu app | `src/fallback.py` |
| **Métricas de coste y ahorro** | No saber cuánto gastas ni cuánto ahorras | `src/costs.py`, `/stats` |
| **Eval de regresión con LLM juez** | Un cambio de prompt/modelo degrada la calidad sin avisar | `eval/` |
| **Observabilidad (Langfuse)** | No poder depurar qué pasó en cada petición | `src/gateway.py` |

## Arquitectura

```
                         POST /v1/chat
                              |
                              v
        +---------------------------------------------+
        |                 GATEWAY                     |
        |  1. Caché semántica  --hit--> responde + ahorra
        |  2. Router (reglas | SLM) -> elige modelo   |
        |  3. Llamada resiliente (retries/breaker)    |
        |  4. Guarda en caché + métricas (coste/ahorro)|
        |  5. (opcional) traza Langfuse               |
        +---------------------------------------------+
              |                |                |
              v                v                v
          Gemini API       Ollama (local)   LiteLLM (opcional)
```

## Puesta en marcha (local)

```bash
cp .env.example .env          # rellena GEMINI_API_KEY (capa gratuita de AI Studio)
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt

# Arranca el gateway
uvicorn src.gateway:app --reload   # http://localhost:8000/docs

# En otra terminal, prueba el cliente de ejemplo (muestra routing, hits y ahorro)
python client_example.py
```

El tercer ejemplo del cliente es un casi-duplicado del primero: deberías ver un
**hit de caché semántica** (coste 0, ahorro registrado) aunque el texto no sea idéntico.

Consulta las métricas acumuladas en cualquier momento:
```bash
curl http://localhost:8000/stats
# si defines GATEWAY_API_KEY (obligatorio en despliegues públicos):
curl -H "Authorization: Bearer $GATEWAY_API_KEY" http://localhost:8000/stats
```

### Routing con el SLM del Proyecto 2 (sinergia)
Sirve el modelo afinado del Proyecto 2 con Ollama y pon en `.env`:
```
ROUTER_MODE=slm
ROUTER_SLM_MODEL=ollama/tu-slm
```
El SLM (barato y local) clasifica cada petición como SIMPLE o COMPLEJA y el gateway
enruta en consecuencia. Si el SLM no está disponible, cae con elegancia a las reglas.

## Evaluación de regresión (la pieza diferencial)

No hay "tests verdes" clásicos para LLMs. La puerta de calidad funciona así:

1. `eval/golden_set.jsonl` define prompts representativos con su **rúbrica**.
2. `eval/ci_eval.py` pasa cada prompt por el gateway (caché desactivada) y un **modelo
   juez** puntúa la respuesta de 1 a 5 contra la rúbrica.
3. Si la **media cae por debajo del umbral** (`EVAL_THRESHOLD`, por defecto 3.5), el
   proceso devuelve código de salida ≠ 0, así que puede bloquear un despliegue.

**No se ejecuta en CI.** Cada caso hace dos llamadas reales a Gemini (la respuesta y el
juez), así que necesita `GEMINI_API_KEY` y la nota cambia de una ejecución a otra. Con
un modelo falso la nota la fijarían los propios fixtures y la puerta pasaría siempre.
Lánzala a mano antes de cambiar prompts, modelos o routing, desde `05-llm-gateway/` y
con `GEMINI_API_KEY` en `.env` o en el entorno:

```bash
python -m eval.ci_eval
```

Para acotar el coste, enruta a los modelos baratos (el juez sigue siendo `JUDGE_MODEL`,
por defecto `gemini-2.5-flash`):

```bash
ROUTER_STRONG_MODEL=gemini-2.5-flash ROUTER_CHEAP_MODEL=gemini-2.5-flash-lite \
FALLBACK_MODEL=gemini-2.5-flash-lite python -m eval.ci_eval
```

## Tests y CI

```bash
PYTHONPATH=. python -m pytest tests -q
```

Los tests simulan los proveedores y los embeddings: no necesitan red, claves ni
modelos. El workflow `ci` de la raíz del repo (`.github/workflows/ci.yml`) los ejecuta
en cada push y PR, junto con `ruff check .` y `python -m compileall`, con Python 3.11.
La evaluación con LLM juez se queda fuera, como se explica arriba.

## Decisiones de ingeniería

- **Caché semántica en CPU con fastembed**, índice numpy + persistencia en disco: arranca
  en cualquier máquina sin servicios extra. A escala se sustituye por Qdrant (mismo principio).
- **Núcleo desacoplado** (`process_request`) reutilizado por la API *y* por la evaluación,
  para que la evaluación no necesite levantar un servidor.
- **Circuit breaker por proveedor**: deja de martillear un servicio caído durante un
  enfriamiento y usa el modelo de respaldo, en lugar de propagar el fallo al usuario.
- **Coste y ahorro medibles**: el valor de un gateway se justifica con números (`/stats`),
  no con intuiciones.

## Despliegue

- [`deploy/deploy_cloudrun.md`](deploy/deploy_cloudrun.md) — Google Cloud Run (scale-to-zero).
- [`deploy/deploy_aws.md`](deploy/deploy_aws.md) — AWS App Runner o ECS Fargate.

## Aviso sobre versiones y precios
Los precios de `costs.py` son de referencia y cambian: actualízalos desde la web del
proveedor antes de presentar cifras de ahorro. Las APIs de `google-genai`/`litellm`
también evolucionan; revisa los pines de `requirements.txt` frente a la documentación vigente.
