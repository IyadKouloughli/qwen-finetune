import os  # Import os for file operations
from datetime import datetime  # Import datetime for timestamps
from datasets import load_from_disk, Dataset, DatasetDict  # Import dataset utilities
from transformers import TrainingArguments  # Import training arguments
from trl import SFTTrainer  # Import SFT trainer
from config import config  # Import configuration
from model_utils import get_bnb_config, load_model, load_tokenizer, apply_lora  # Import model utilities

def load_processed_dataset() -> Dataset:
    """
    Loads the tokenized dataset from disk.
    Raises a clear error if prepare_data.py has not been run yet.
    Returns a plain Dataset (train split) ready for SFTTrainer.
    """
    if not os.path.exists(config.data_processed_dir):  # Check if processed data exists
        raise FileNotFoundError(  # Raise error if not found
            f"Processed dataset not found at: {config.data_processed_dir}\n"
            "Please run `python src/prepare_data.py` first."
        )

    data = load_from_disk(config.data_processed_dir)  # Load dataset from disk

    # load_from_disk returns a DatasetDict if a DatasetDict was saved,
    # or a plain Dataset if a plain Dataset was saved.
    # prepare_data.py saves a plain Dataset, but handle both cases defensively.
    if isinstance(data, DatasetDict):  # Check if DatasetDict
        dataset = data["train"]  # Get train split
    else:  # If plain Dataset
        dataset = data  # Use as is

    print(f"Loaded processed dataset: {len(dataset)} samples.")  # Print sample count
    return dataset  # Return dataset

def get_training_args() -> TrainingArguments:
    """
    Builds and returns TrainingArguments from config values.
    """
    return TrainingArguments(  # Create and return TrainingArguments
        output_dir=config.output_dir,  # Output directory
        num_train_epochs=config.num_train_epochs,  # Number of epochs
        per_device_train_batch_size=config.per_device_train_batch_size,  # Batch size
        gradient_accumulation_steps=config.gradient_accumulation_steps,  # Gradient accumulation
        learning_rate=config.learning_rate,  # Learning rate
        warmup_steps=config.warmup_steps,  # Warmup steps
        save_strategy=config.save_strategy,  # Save strategy
        save_total_limit=config.save_total_limit,  # Save limit
        logging_steps=config.logging_steps,  # Logging steps
        fp16=False,  # FP16 disabled
        bf16=False,  # BF16 disabled
        optim=config.optim,  # Optimizer
        report_to="none",               # No wandb or tensorboard — keep it simple
        load_best_model_at_end=False,   # Not needed for causal LM finetuning
        gradient_checkpointing=True,    # Saves VRAM at cost of small speed decrease
        dataloader_num_workers=0,       # Required on Colab to avoid multiprocessing errors
        remove_unused_columns=False,    # Columns already cleaned in prepare_data.py
    )

def train() -> None:
    """
    Main QLoRA finetuning function.
    Loads data and model, trains, and saves the final LoRA adapter.
    """
    start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # Get start time
    print(f"--- Starting QLoRA finetuning at {start_time} ---")  # Print start message

    # 1. Ensure output folders exist
    config.create_dirs()  # Create necessary directories

    # 2. Load preprocessed dataset
    dataset = load_processed_dataset()  # Load processed dataset

    # 3. Load model and tokenizer
    print("Loading 4-bit quantized model...")  # Print loading message
    bnb_config = get_bnb_config()  # Get quantization config
    model = load_model(bnb_config)  # Load model
    tokenizer = load_tokenizer()  # Load tokenizer

    # 4. Apply LoRA adapters
    print("Applying LoRA adapters...")  # Print LoRA message
    model = apply_lora(model)  # Apply LoRA

    # 5. Build training arguments
    training_args = get_training_args()  # Get training arguments

    # 6. Build trainer
    # Note: peft_config is NOT passed here because we applied LoRA manually
    # via apply_lora() above. Passing it again would apply LoRA twice.
    trainer = SFTTrainer(  # Create SFT trainer
        model=model,  # Model
        train_dataset=dataset,  # Training dataset
        processing_class=tokenizer,  # Tokenizer
        args=training_args,  # Training arguments
    )

    # 7. Resume from checkpoint if one exists
    resume_from_checkpoint = None  # Initialize checkpoint
    if os.path.exists(config.output_dir):  # Check if output dir exists
        checkpoints = [  # List checkpoints
            d for d in os.listdir(config.output_dir)
            if d.startswith("checkpoint-")
        ]
        if checkpoints:  # If checkpoints exist
            resume_from_checkpoint = True  # Set resume to True
            print(f"Found checkpoints in {config.output_dir} — resuming training.")  # Print resume message

    # 8. Train
    print("Training started. This will take ~45 minutes on Colab T4...")  # Print training start
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)  # Start training

    # 9. Save final adapter and tokenizer to Drive
    print(f"Training complete. Saving final adapter to: {config.final_adapter_dir}")  # Print saving message
    trainer.model.save_pretrained(config.final_adapter_dir)  # Save model
    tokenizer.save_pretrained(config.final_adapter_dir)  # Save tokenizer

    end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # Get end time
    print(f"Done. Finished at {end_time}.")  # Print end message
    print(f"Adapter saved to: {config.final_adapter_dir}")  # Print save location

if __name__ == "__main__":  # Check if run directly
    train()  # Execute train function
