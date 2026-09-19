# Validacion local

La cache separa peticiones por modelo forzado y pista de tarea. Sus actualizaciones se sincronizan en el proceso; los archivos heredados JSONL y NPY se conservan y se validan al cargar. No se admite compartir la misma ruta entre procesos escritores.

El identificador del proveedor ya no instancia clientes antes del control de errores. Se conservan las dos formas ollama/model y ollama:model.

Pruebas: PYTHONPATH=. python -m pytest tests -q. No necesitan modelos ni servicios externos.
