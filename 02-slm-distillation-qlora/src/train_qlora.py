"""Fine-tuning del student con QLoRA usando Unsloth.

Unsloth aplica kernels optimizados que reducen VRAM y aceleran ~2x. Un modelo 4B
en 4-bit + adaptadores LoRA cabe holgadamente en los 8 GB de una RTX 4070 Laptop.

Ejecuta esto en tu GPU local (WSL2) o en una L4 spot en la nube (ver deploy/)."""
from __future__ import annotations

from src import config


def load_dataset_chatml(tokenizer):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=str(config.TRAIN_FILE), split="train")

    def fmt(ex):
        messages = [
            {"role": "user", "content": f"{ex['instruction']}\n\nFACTURA:\n{ex['input']}"},
            {"role": "assistant", "content": ex["output"]},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        return {"text": text}

    return ds.map(fmt, remove_columns=ds.column_names)


def main() -> None:
    # Unsloth parchea trl, transformers y peft al importarse: si van antes, se
    # entrena sin sus optimizaciones (más lento y con riesgo de OOM). El
    # `isort: split` evita que ordenar los imports alfabéticamente lo cambie.
    from unsloth import FastLanguageModel
    # isort: split
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.STUDENT_MODEL,
        max_seq_length=config.MAX_SEQ_LEN,
        load_in_4bit=True,
        dtype=None,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",  # clave para caber en 8 GB
        random_state=42,
    )

    dataset = load_dataset_chatml(tokenizer)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_seq_length=config.MAX_SEQ_LEN,
            per_device_train_batch_size=config.BATCH_SIZE,
            gradient_accumulation_steps=config.GRAD_ACCUM,
            num_train_epochs=config.EPOCHS,
            learning_rate=config.LEARNING_RATE,
            warmup_ratio=0.05,
            logging_steps=10,
            optim="adamw_8bit",
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=str(config.OUTPUT_DIR),
            report_to="none",
        ),
    )

    trainer.train()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(config.OUTPUT_DIR))       # guarda solo los adaptadores LoRA
    tokenizer.save_pretrained(str(config.OUTPUT_DIR))
    print(f"Adaptadores LoRA guardados en {config.OUTPUT_DIR}")

    # Merge a 16-bit para inferencia/export (opcional, requiere algo más de VRAM/RAM).
    config.MERGED_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(str(config.MERGED_DIR), tokenizer, save_method="merged_16bit")
    print(f"Modelo fusionado (16-bit) en {config.MERGED_DIR}")


if __name__ == "__main__":
    main()
