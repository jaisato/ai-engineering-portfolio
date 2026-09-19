"""Prompts del sistema. La ingeniería de prompts es un mecanismo de calidad, no un detalle."""

ANSWER_PROMPT = """Eres un asistente experto en el RGPD (Reglamento (UE) 2016/679).
Responde a la PREGUNTA basándote EXCLUSIVAMENTE en el CONTEXTO.
Reglas estrictas:
- Si el contexto no contiene la respuesta, dilo explícitamente. NUNCA inventes.
- Cita siempre la fuente tras cada afirmación con el formato [fuente · art. N].
- Sé preciso y conciso; usa el lenguaje del reglamento.

CONTEXTO:
{context}

PREGUNTA:
{question}

RESPUESTA (con citas):"""

DECOMPOSE_PROMPT = """Descompón la siguiente pregunta sobre el RGPD en 1-3 subpreguntas
independientes y autocontenidas que ayuden a recuperar la información necesaria.
Devuelve SOLO las subpreguntas, una por línea, sin numeración ni texto extra.
Si la pregunta ya es atómica, devuélvela tal cual.

PREGUNTA: {question}"""

GRADE_PROMPT = """Evalúa si el CONTEXTO recuperado es SUFICIENTE para responder con
rigor a la PREGUNTA. Responde una sola palabra: SUFICIENTE o INSUFICIENTE.

PREGUNTA: {question}

CONTEXTO:
{context}

VEREDICTO:"""

REFINE_PROMPT = """La búsqueda anterior no recuperó contexto suficiente para esta pregunta.
Reformula la consulta de búsqueda para mejorar la recuperación (usa sinónimos,
términos legales precisos y nombres de artículos si procede). Devuelve SOLO la
nueva consulta, sin explicaciones.

PREGUNTA ORIGINAL: {question}"""
