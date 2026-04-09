import os  # Import os for file operations
from datasets import load_dataset, DatasetDict, Dataset  # Import dataset utilities
from typing import Dict, Any  # Import type hints
from config import config  # Import configuration
from model_utils import load_tokenizer  # Import tokenizer loading function

def format_prompt(example: Dict[str, Any]) -> Dict[str, str]:
    """
    Formats a single dataset sample into the Alpaca instruction template.
    """
    instruction = example.get("instruction", "")  # Extract instruction from example
    input_text = example.get("input", "")  # Extract input text
    response = example.get("output", "")  # Extract response

    formatted_prompt = f"### Instruction:\n{instruction}\n\n"  # Start with instruction section

    if input_text and input_text.strip():  # Check if input text exists
        formatted_prompt += f"### Input:\n{input_text}\n\n"  # Add input section if present

    formatted_prompt += f"### Response:\n{response}"  # Add response section

    return {"text": formatted_prompt}  # Return formatted prompt as dict

def load_raw_dataset() -> Dataset:
    """
    Loads the dataset from HuggingFace Hub and returns the train split.
    CodeAlpaca-20k only has a train split so we extract it immediately.
    """
    print(f"Loading dataset: {config.dataset_name}")  # Print dataset loading message
    dataset = load_dataset(config.dataset_name)  # Load dataset from HuggingFace

    if isinstance(dataset, DatasetDict):  # Check if dataset is a DatasetDict
        for split in dataset.keys():  # Iterate over splits
            print(f"  Split '{split}': {len(dataset[split])} samples")  # Print split info
        # Extract train split — all downstream functions work on a plain Dataset
        train_dataset = dataset["train"]  # Get train split
    else:  # If it's a plain Dataset
        print(f"  Total samples: {len(dataset)}")  # Print total samples
        train_dataset = dataset  # Use as train dataset

    print(f"Using {len(train_dataset)} training samples.")  # Print number of samples
    return train_dataset  # Return the train dataset

def prepare_dataset(dataset: Dataset, tokenizer: Any) -> Dataset:
    """
    Formats, tokenizes and cleans the dataset for training.
    Returns a plain Dataset with only: input_ids, attention_mask, labels.
    """
    print("Formatting prompts...")  # Print formatting message
    # format_prompt adds a "text" column — original columns are still present here
    dataset = dataset.map(format_prompt)  # Apply formatting to each sample

    print("Tokenizing dataset...")  # Print tokenizing message

    def tokenize_func(examples):  # Define tokenization function
        result = tokenizer(  # Tokenize the text
            examples["text"],  # Get text from examples
            truncation=True,  # Truncate if too long
            max_length=config.max_seq_length,  # Set max length
            padding=False,  # No padding
        )
        # labels = input_ids is required for causal LM loss computation
        result["labels"] = result["input_ids"].copy()  # Copy input_ids to labels
        return result  # Return tokenized result

    # Remove ALL existing columns after tokenizing so only
    # input_ids, attention_mask, labels remain.
    # We include "text" here because format_prompt added it and it must also go.
    all_columns = dataset.column_names  # Get all column names

    processed_dataset = dataset.map(  # Map tokenization function
        tokenize_func,  # Tokenization function
        batched=True,  # Process in batches
        remove_columns=all_columns,  # Remove all original columns
    )

    print(f"Sample count after processing: {len(processed_dataset)}")  # Print processed count

    # Decode first sample back to text so the user can verify formatting
    decoded_text = tokenizer.decode(processed_dataset[0]["input_ids"])  # Decode first sample
    print("\n--- Formatted sample preview ---")  # Print preview header
    print(decoded_text[:500], "..." if len(decoded_text) > 500 else "")  # Print preview
    print("--------------------------------\n")  # Print separator

    return processed_dataset  # Return processed dataset

def save_dataset(dataset: Dataset) -> None:
    """
    Saves the processed Dataset to disk in Arrow format.
    """
    print(f"Saving dataset to: {config.data_processed_dir}")  # Print saving message
    dataset.save_to_disk(config.data_processed_dir)  # Save dataset to disk

    total_size = 0  # Initialize total size
    for dirpath, _, filenames in os.walk(config.data_processed_dir):  # Walk through directory
        for f in filenames:  # For each file
            total_size += os.path.getsize(os.path.join(dirpath, f))  # Add file size

    print(f"Dataset saved. Total disk size: {total_size / (1024 * 1024):.2f} MB")  # Print total size

def main() -> None:
    """
    Main data preparation pipeline. Run this once before training.
    """
    print("Starting data preparation...")  # Print start message
    config.create_dirs()  # Create necessary directories

    raw_dataset = load_raw_dataset()  # Load raw dataset
    tokenizer = load_tokenizer()  # Load tokenizer
    processed_dataset = prepare_dataset(raw_dataset, tokenizer)  # Prepare dataset
    save_dataset(processed_dataset)  # Save processed dataset

    print("Data preparation complete.")  # Print completion message

if __name__ == "__main__":  # Check if run directly
    main()  # Execute main function
