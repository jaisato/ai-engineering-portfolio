# Validacion local

Los datos se separan del script. Se escapan los nombres de archivo y se limpia el contenedor incluso cuando fallan los logs. Las figuras excluyen enlaces simbolicos.

Ejecutar desde esta carpeta: PYTHONPATH=. python -m pytest tests -q. Las pruebas usan dobles; no invocan Docker ni modelos.
