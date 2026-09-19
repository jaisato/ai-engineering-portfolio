"""Esquema objetivo de la extracción estructurada (facturas -> JSON).

El esquema es el 'contrato' que tanto el teacher como el student deben cumplir.
Validamos toda salida contra este modelo Pydantic: lo que no valida, se descarta
del dataset (control de calidad de los datos sintéticos)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    description: str
    quantity: float
    unit_price: float
    amount: float


class Invoice(BaseModel):
    invoice_number: str = Field(..., description="Número de factura")
    issue_date: str = Field(..., description="Fecha de emisión (YYYY-MM-DD)")
    supplier_name: str
    supplier_tax_id: str | None = Field(None, description="NIF/CIF/VAT del emisor")
    customer_name: str
    currency: str = Field("EUR", description="Código ISO 4217")
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: float
    tax_amount: float
    total: float


def schema_json() -> str:
    """Devuelve el JSON Schema como string, para inyectarlo en los prompts."""
    import json

    return json.dumps(Invoice.model_json_schema(), ensure_ascii=False, indent=2)
