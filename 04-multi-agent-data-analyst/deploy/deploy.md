# Despliegue — Analista de datos multi-agente

Este proyecto tiene una particularidad: **ejecuta código en contenedores Docker**.
Eso condiciona dónde puede desplegarse. Aquí tienes las opciones, de menos a más esfuerzo.

## 1. Demo local (recomendada para enseñar el proyecto)

```bash
# 1) Construye la imagen del sandbox (una vez)
docker build -t data-analyst-sandbox:latest ./sandbox

# 2) Lanza la app (Gradio) hablando con el Docker del host
docker compose up --build
# Abre http://localhost:7860
```

O sin Docker para la app (más simple en WSL2, con tu Docker Desktop activo):

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
docker build -t data-analyst-sandbox:latest ./sandbox
python app.py
```

## 2. Hugging Face Spaces (demo pública) — con matices

Spaces **no permite Docker-in-Docker**, así que el sandbox basado en `docker run`
no funciona tal cual. Dos caminos:

- **Modo "solo demostración"**: despliega la UI y el grafo, pero sustituye el backend
  de ejecución por un sandbox de proceso restringido (p. ej. `subprocess` con
  límites + `resource` + sin red por firewall del Space). Menos aislamiento, suficiente
  para una demo pública de bajo riesgo.
- **Backend de ejecución externo**: mantén la UI en Spaces y delega la ejecución a un
  servicio propio (Cloud Run con un endpoint que recibe código y devuelve stdout/figuras).
  Es la arquitectura "de verdad" y la que conviene contar en una entrevista.

## 3. Producción real: separar UI y ejecución

Patrón recomendado:

```
[ UI / API ]  ->  [ Servicio de ejecución aislado ]
 Cloud Run        Cloud Run Jobs / GKE con gVisor o Kata Containers
```

- La **UI/API** (este repo, sin el socket Docker) corre en Cloud Run (scale-to-zero).
- El **ejecutor** corre cada análisis como un *job* efímero con un runtime reforzado
  (gVisor/Kata) en lugar de compartir el daemon Docker. Nunca montes
  `/var/run/docker.sock` en un servicio expuesto a internet.
- Límites por job: CPU, memoria, timeout, sin red saliente salvo allowlist.

### Coste (encaja en 130 €/mes)
- Cloud Run scale-to-zero: ~0 € en reposo; pagas solo por ejecución.
- Los jobs son segundos de CPU; con uso de portfolio, calderilla.
- LLM: Gemini en capa gratuita para desarrollo; si usas modelo de pago, el coste por
  análisis es de céntimos.

## Observabilidad (Langfuse)
Descomenta el bloque `langfuse` + `db` en `docker-compose.yml`, pon `LANGFUSE_ENABLED=true`
y las claves en `.env`. Verás cada análisis como una traza: plan, código, intentos de
recuperación y latencia por nodo. Es justo lo que esperas poder enseñar de un agente.
