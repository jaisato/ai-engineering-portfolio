"""Exporta el modelo fusionado a GGUF cuantizado, listo para Ollama/llama.cpp.

GGUF Q4_K_M es el punto dulce calidad/tamaño para servir en CPU o GPU modesta.
Unsloth puede exportar directamente; alternativamente usa llama.cpp."""
from __future__ import annotations

from src import config


def main() -> None:
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(config.OUTPUT_DIR),
        max_seq_length=config.MAX_SEQ_LEN,
        load_in_4bit=True,
    )
    config.GGUF_DIR.mkdir(parents=True, exist_ok=True)
    # Exporta a GGUF con cuantización Q4_K_M (y Q5_K_M si quieres comparar).
    model.save_pretrained_gguf(str(config.GGUF_DIR), tokenizer, quantization_method="q4_k_m")
    print(f"GGUF en {config.GGUF_DIR}")
    print("Para servirlo con Ollama, crea un Modelfile apuntando al .gguf y `ollama create`.")


if __name__ == "__main__":
    main()
