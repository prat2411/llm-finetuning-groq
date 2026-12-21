"""QLoRA fine-tuning on a free Colab T4 GPU.

Run from the project root:  python -m train.train_lora
Quick check first:          python -m train.train_lora --max-steps 5
"""

import argparse
import json
from datetime import date

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

import config

BATCH_SIZE = 8
GRAD_ACCUMULATION = 2  # 8 x 2 = 16 examples per update, with the memory use of only 8
LEARNING_RATE = 2e-4
EVAL_EVERY = 100

LORA = {
    "r": 16,  # size of the small trainable matrices
    "lora_alpha": 32,  # scales the LoRA update (alpha / r = 2)
    "lora_dropout": 0.05,  # light regularization, the dataset is small
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],  # the attention layers
}


def load_quantized_model():
    """Load the frozen base model in 4 bits. This is the 'Q' in QLoRA."""
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",  # 4-bit format designed for neural network weights
        bnb_4bit_use_double_quant=True,  # saves a little more memory
        bnb_4bit_compute_dtype=torch.float16,  # T4 has no bf16 support, so fp16
    )
    return AutoModelForCausalLM.from_pretrained(
        config.BASE_MODEL,
        quantization_config=quantization,
        dtype=torch.float16,
        device_map={"": 0},  # everything on the one GPU
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=config.MAX_STEPS)
    args = parser.parse_args()

    config.require_env("HF_USER")
    token = config.require_env("HF_TOKEN")
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. In Colab: Runtime -> Change runtime type -> T4 GPU.")

    # "prompt" + "completion" columns tell TRL to compute the loss only on the
    # completion (the price), so the model is not trained to write descriptions.
    dataset = load_dataset(config.DATASET_REPO, token=token)
    dataset = dataset.select_columns(["prompt", "completion"])

    # A short test run must not replace the real adapter or the real log.
    is_test_run = args.max_steps < config.MAX_STEPS

    training_config = SFTConfig(
        output_dir="outputs/price-estimator-lora",
        max_steps=args.max_steps,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,  # below 1 means a share: the first 5% of the steps
        max_length=config.MAX_LENGTH,
        completion_only_loss=True,
        activation_checkpointing=True,  # new name of gradient checkpointing: less memory, slower
        fp16=True,
        bf16=False,  # TRL turns bf16 on by default, which a T4 cannot do
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=EVAL_EVERY,
        # Each save also pushes the adapter, so a Colab disconnect does not lose everything.
        save_strategy="steps",
        save_steps=EVAL_EVERY,
        save_total_limit=2,
        push_to_hub=not is_test_run,
        hub_model_id=config.ADAPTER_REPO,
        hub_token=token,
        report_to="none",
        seed=config.SEED,
    )

    trainer = SFTTrainer(
        model=load_quantized_model(),
        args=training_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=AutoTokenizer.from_pretrained(config.BASE_MODEL),
        peft_config=LoraConfig(task_type="CAUSAL_LM", **LORA),
    )
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"Trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    result = trainer.train()
    print(f"Training took {result.metrics['train_runtime'] / 60:.1f} minutes")

    if is_test_run:
        print("Test run finished: nothing was saved to results/ or to the Hub.")
        return

    log = {
        "date": date.today().isoformat(),
        "base_model": config.BASE_MODEL,
        "adapter_repo": config.ADAPTER_REPO,
        "dataset_repo": config.DATASET_REPO,
        "gpu": torch.cuda.get_device_name(0),
        "n_train": len(dataset["train"]),
        "n_validation": len(dataset["validation"]),
        "steps": trainer.state.global_step,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation": GRAD_ACCUMULATION,
        "learning_rate": LEARNING_RATE,
        "max_length": config.MAX_LENGTH,
        "lora": LORA,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "train_minutes": round(result.metrics["train_runtime"] / 60, 1),
        "history": trainer.state.log_history,
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "training_log.json").write_text(json.dumps(log, indent=2))

    trainer.push_to_hub()  # pushes only the small adapter, not the base model
    print(f"Adapter: https://huggingface.co/{config.ADAPTER_REPO}")


if __name__ == "__main__":
    main()
