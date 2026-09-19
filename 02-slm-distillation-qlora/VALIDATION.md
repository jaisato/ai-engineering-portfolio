# Validación de correcciones

La evaluación valida que hay ejemplos antes de importar o cargar el modelo y omite líneas vacías del JSONL. 3 pruebas sin modelos con `PYTHONPATH=. python -m pytest tests`.

Las pruebas aisladas solo necesitan `python -m pip install -r requirements-test.txt`; no requieren instalar los modelos o librerías GPU.
