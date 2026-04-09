import os
from dataclasses import dataclass, field
from typing import List

@dataclass
class TrainingConfig:
    """Configuration for QLoRA finetuning of Qwen2.5-Coder-1.5B."""

    # --- MODEL ---
    model_name: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct"  # Pre-trained model to finetune
    dataset_name: str = "sahil2801/CodeAlpaca-20k"       # Dataset for finetuning

    # --- PATHS ---
    drive_base: str = "/content/drive/MyDrive/qwen-finetune" # Base Google Drive path
    data_raw_dir: str = field(init=False)                    # Path for raw data
    data_processed_dir: str = field(init=False)              # Path for tokenized data
    output_dir: str = field(init=False)                       # Path for training checkpoints
    final_adapter_dir: str = field(init=False)                # Path for final LoRA weights

    # --- LORA ---
    lora_r: int = 16                                         # Rank of LoRA adapters
    lora_alpha: int = 32                                     # Alpha scaling for LoRA
    lora_dropout: float = 0.05                               # Dropout for LoRA layers
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"]) # Target attention layers
    lora_bias: str = "none"                                  # Bias configuration for LoRA

    # --- TRAINING ---
    num_train_epochs: int = 3                                # Total training epochs
    per_device_train_batch_size: int = 4                     # Batch size per GPU
    gradient_accumulation_steps: int = 4                     # Steps for gradient accumulation
    learning_rate: float = 2e-4                              # Initial learning rate
    warmup_steps: int = 100                                  # Number of warmup steps
    max_seq_length: int = 1024                               # Maximum sequence length
    save_strategy: str = "epoch"                             # Checkpoint saving frequency
    save_total_limit: int = 2                                # Max number of checkpoints to keep
    logging_steps: int = 10                                  # Frequency of training logs
    fp16: bool = False                                        # Whether to use FP16 precision
    optim: str = "paged_adamw_8bit"                         # Optimizer choice (efficient 8-bit)

    # --- HUB ---
    hub_model_id: str = "iyadkl/qwen-coder-finetuned"  # Hugging Face Hub repository ID
    push_to_hub: bool = True                           # Whether to upload model to Hub

    def __post_init__(self):
        """Compute derived paths from drive_base."""
        self.data_raw_dir = os.path.join(self.drive_base, "data/raw")  # Set path for raw data directory by joining base path with 'data/raw'
        self.data_processed_dir = os.path.join(self.drive_base, "data/processed")  # Set path for processed data directory
        self.output_dir = os.path.join(self.drive_base, "outputs/checkpoints")  # Set path for training checkpoints
        self.final_adapter_dir = os.path.join(self.drive_base, "outputs/final_adapter")  # Set path for final LoRA adapter

    def create_dirs(self):
        """Create all necessary directories if they don't exist."""
        os.makedirs(self.data_raw_dir, exist_ok=True)  # Create raw data directory if it doesn't exist
        os.makedirs(self.data_processed_dir, exist_ok=True)  # Create processed data directory
        os.makedirs(self.output_dir, exist_ok=True)  # Create output directory for checkpoints
        os.makedirs(self.final_adapter_dir, exist_ok=True)  # Create final adapter directory

# Create a default instance for easy import
config = TrainingConfig()  # Instantiate the TrainingConfig class with default values
