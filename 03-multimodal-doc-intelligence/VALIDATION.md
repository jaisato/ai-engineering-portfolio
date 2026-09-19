# Validación de correcciones

La evaluación rechaza conjuntos vacíos y backends desconocidos antes de importar Gemini o VLM. 5 pruebas sin inferencia con `PYTHONPATH=. python -m pytest tests`.

Las pruebas aisladas solo necesitan `python -m pip install -r requirements-test.txt`; no requieren instalar los modelos o librerías GPU.
