# Entrenamiento en la nube (GPU L4 spot) y despliegue de la demo

Tu RTX 4070 (8 GB) entrena un 4B con QLoRA sin problema. Usa la nube si quieres
entrenar modelos mayores (7-9B), lotes más grandes o liberar tu portátil.

## Cuándo entrenar en local vs. nube

| Caso | Dónde | Por qué |
|------|-------|---------|
| Student 3-4B, QLoRA, datasets pequeños/medios | **Local (WSL2)** | Cabe en 8 GB; gratis |
| Student 7-9B o contextos largos | **GCP L4 (24 GB) spot** | Más VRAM; ~0,25-0,45 €/h |
| Barridos de hiperparámetros | Nube | Paraleliza y apaga al terminar |

## Opción A — GCP con GPU L4 (spot/preemptible)

```bash
# VM con L4. Spot abarata ~60-70%. Imagen Deep Learning con CUDA preinstalado.
gcloud compute instances create slm-train \
  --zone=europe-west4-a \
  --machine-type=g2-standard-8 \
  --accelerator=type=nvidia-l4,count=1 \
  --provisioning-model=SPOT \
  --image-family=common-cu124 --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB --maintenance-policy=TERMINATE

gcloud compute ssh slm-train --zone=europe-west4-a
# En la VM:
git clone TU_REPO && cd 02-slm-distillation-qlora
uv venv --python 3.11 && source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt
# (configura .env con GEMINI_API_KEY)
python -m src.generate_dataset
python -m src.train_qlora
python -m src.evaluate

# Descarga los adaptadores y APAGA la VM (clave para no gastar):
gcloud compute scp --recurse slm-train:~/.../outputs ./outputs --zone=europe-west4-a
gcloud compute instances delete slm-train --zone=europe-west4-a
```

> **Disciplina de coste:** las VM spot pueden ser desalojadas; guarda checkpoints
> a menudo. Borra la VM al terminar — el mayor gasto evitable es dejarla encendida.

## Opción B — AWS (g6.xlarge con L4)

Equivalente con `aws ec2 run-instances` sobre una **Deep Learning AMI** y
`--instance-market-options` para spot. Misma lógica: entrena, descarga, termina.

## Publicar el modelo (Hugging Face Hub)

```bash
huggingface-cli login
huggingface-cli upload TU_USUARIO/slm-invoice-extractor ./outputs/merged-16bit
```

Sube también el GGUF (`outputs/gguf`) para que cualquiera lo use con Ollama.

## Servir la demo

- **Más simple:** exporta a GGUF (`python -m src.export_gguf`), créate un `Modelfile`
  y sírvelo con **Ollama**; la demo Gradio (`app.py`) lo consume. Despliega en un
  HF Space (CPU) o en una VM pequeña.
- **HF Inference Endpoints:** sube el modelo fusionado y crea un endpoint (de pago
  por hora; apágalo cuando no lo uses).

## Datasets y fuentes fiables

Este proyecto **genera sus propios datos sintéticos** con el teacher (no requiere
dataset externo). Si quieres validar contra datos reales:

- **FATURA / RVL-CDIP / SROIE** — datasets públicos de facturas y recibos (búscalos
  en Hugging Face Datasets; revisa la licencia de cada uno).
- **DocILE** — benchmark de extracción de información en documentos.

> Para entrenar con documentos reales necesitarás OCR previo (texto) o saltar al
> enfoque multimodal del **Proyecto 3** (imagen → JSON sin OCR explícito).
