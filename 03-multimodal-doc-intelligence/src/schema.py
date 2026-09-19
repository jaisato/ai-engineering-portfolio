"""Esquemas de extracción multimodal. Mismo principio que el Proyecto 2: el esquema
es el contrato y el validador de calidad."""
from __future__ import annotations

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None


class Document(BaseModel):
    doc_type: str = Field(..., description="factura | recibo | nómina | albarán | otro")
    issuer: str | None = None
    issue_date: str | None = Field(None, description="YYYY-MM-DD")
    total: float | None = None
    currency: str | None = "EUR"
    line_items: list[LineItem] = Field(default_factory=list)
    raw_summary: str = Field(..., description="Resumen en 1-2 frases del contenido")


class TableExtraction(BaseModel):
    """Resultado de chart-to-table / table extraction."""
    columns: list[str]
    rows: list[list[str]]
    notes: str | None = None


def document_schema_json() -> str:
    import json
    return json.dumps(Document.model_json_schema(), ensure_ascii=False, indent=2)
