# Despliegue en AWS

Dos rutas según cuánto control quieras.

## Opción A — AWS App Runner (la más simple, equivalente a Cloud Run)
1. Sube la imagen a Amazon ECR:
   ```bash
   aws ecr create-repository --repository-name llm-gateway
   docker build -t llm-gateway .
   docker tag llm-gateway:latest <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com/llm-gateway:latest
   aws ecr get-login-password | docker login --username AWS --password-stdin <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com
   docker push <ACCOUNT>.dkr.ecr.<REGION>.amazonaws.com/llm-gateway:latest
   ```
2. Crea un servicio App Runner desde esa imagen (puerto 8000). Inyecta `GEMINI_API_KEY` y `GATEWAY_API_KEY`
   desde **AWS Secrets Manager** y las variables de routing como configuración del servicio.
3. App Runner gestiona HTTPS y autoescalado; puede escalar a baja concurrencia para abaratar.

## Opción B — ECS Fargate (más control de red/coste)
- Define una *task* Fargate con la imagen de ECR, 0.25–0.5 vCPU y 1 GB.
- Ponla tras un Application Load Balancer.
- Secretos vía Secrets Manager; logs a CloudWatch.
- Para scale-to-zero real, App Runner es más cómodo; Fargate conviene si ya tienes VPC/ALB.

## Caché y observabilidad
- Caché persistente compartida: sustituye el backend por **Qdrant** (en EC2/ECS o gestionado).
- Trazas: Langfuse autohospedado (ECS) o su nube.

## Coste (dentro de 130 €/mes)
- App Runner con baja concurrencia: pocos € si el tráfico es de portfolio.
- El ahorro real lo aporta el routing + la caché (medido en `/stats`), no el hosting.
