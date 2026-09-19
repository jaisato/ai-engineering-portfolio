# Imagen del SANDBOX donde se ejecuta el código generado por el agente.
# Es deliberadamente mínima: solo las librerías de análisis. No expone red en
# tiempo de ejecución (lo fuerza el orquestador con network_disabled=True).
FROM python:3.11-slim

# Librerías de análisis de datos (sin acceso a red en runtime).
RUN pip install --no-cache-dir \
    pandas==2.2.3 \
    numpy==2.1.3 \
    matplotlib==3.9.2 \
    scikit-learn==1.5.2 \
    scipy==1.14.1

# Usuario sin privilegios (defensa en profundidad).
RUN useradd -m -u 1000 sandbox
USER 1000:1000

WORKDIR /work
# El orquestador monta el script y los datos y lanza: python /work/script.py
CMD ["python", "--version"]
