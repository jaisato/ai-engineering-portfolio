"""Prompts del analista multi-agente.

Cada prompt corresponde a un "rol" del pipeline: planificador, programador,
reparador y redactor. Separarlos hace el sistema legible y evaluable, y permite
ajustar cada paso de forma independiente (un patrón clave en sistemas agénticos).
"""

PLAN_PROMPT = """Eres un analista de datos senior. Dada la pregunta del usuario y \
una vista previa del dataset, redacta un PLAN de análisis breve (3-6 pasos numerados).
No escribas código todavía. Sé concreto sobre qué columnas usar y qué cálculos o \
gráficos responden a la pregunta.

PREGUNTA:
{question}

VISTA PREVIA DEL DATASET:
{schema_preview}

PLAN:"""

CODE_PROMPT = """Eres un programador de análisis de datos. Escribe código Python que \
ejecute el plan y responda a la pregunta.

REGLAS ESTRICTAS:
- El dataset ya está disponible en la variable global DATA (ruta a un CSV). Cárgalo con pandas: df = pd.read_csv(DATA).
- Usa solo pandas, numpy, matplotlib (y scikit-learn/scipy si hiciera falta). NO accedas a la red ni al sistema de ficheros fuera de DATA.
- Imprime con print() todos los hallazgos numéricos relevantes (no asumas que se ven solos).
- Si generas gráficos, créalos con matplotlib (plt). NO llames a plt.show(); las figuras se guardan automáticamente.
- Devuelve ÚNICAMENTE el bloque de código Python, sin explicaciones ni markdown.

PREGUNTA:
{question}

PLAN:
{plan}

VISTA PREVIA DEL DATASET:
{schema_preview}

CÓDIGO PYTHON:"""

FIX_PROMPT = """El código que generaste falló al ejecutarse en el sandbox. Corrígelo.

REGLAS: las mismas de antes (usa la variable DATA, solo pandas/numpy/matplotlib, \
imprime hallazgos, no uses plt.show(), devuelve solo el código).

PREGUNTA:
{question}

CÓDIGO ANTERIOR:
{code}

ERROR (stderr):
{stderr}

CÓDIGO PYTHON CORREGIDO:"""

REPORT_PROMPT = """Eres un analista de datos. Redacta un informe final claro en Markdown \
que responda a la pregunta del usuario, basándote EXCLUSIVAMENTE en la salida real de la \
ejecución. No inventes cifras: si un dato no aparece en la salida, no lo afirmes.

PREGUNTA:
{question}

PLAN SEGUIDO:
{plan}

SALIDA DE LA EJECUCIÓN (stdout):
{stdout}

NÚMERO DE FIGURAS GENERADAS: {n_figures}

Estructura sugerida: un titular con la respuesta directa, los hallazgos clave con sus \
cifras, y una nota de limitaciones si procede. INFORME:"""
