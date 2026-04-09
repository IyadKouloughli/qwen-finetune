import torch  # Import PyTorch for tensor operations
from transformers import (  # Import transformers components
    AutoModelForCausalLM,  # For loading causal language models
    AutoTokenizer,  # For loading tokenizers
    BitsAndBytesConfig,  # For quantization configuration
    PreTrainedModel,  # Base class for models
    PreTrainedTokenizer,  # Base class for tokenizers
)
from peft import (  # Import PEFT components for LoRA
    LoraConfig,  # Configuration for LoRA
    get_peft_model,  # Function to apply LoRA to model
    prepare_model_for_kbit_training,  # Prepare model for k-bit training
    PeftModel,  # PEFT model class
)
# Assuming config.py is in the same directory
from config import config  # Import configuration

def get_bnb_config() -> BitsAndBytesConfig:
    """
    Returns a BitsAndBytesConfig object for 4-bit quantization.
    """
    return BitsAndBytesConfig(  # Create and return quantization config
        load_in_4bit=True,              # Enable 4-bit quantization
        bnb_4bit_quant_type="nf4",      # Normalized Float 4 (weights are concentrated around 0)
        bnb_4bit_use_double_quant=True, # Quantize the quantization constants for more memory savings
        bnb_4bit_compute_dtype=torch.bfloat16 # Compute in bfloat16 for better stability
    )

def load_model(bnb_config: BitsAndBytesConfig) -> PreTrainedModel:
    """
    Loads the pre-trained model from HuggingFace with 4-bit quantization.
    """
    print(f"Loading model: {config.model_name}")  # Print loading message with model name
    model = AutoModelForCausalLM.from_pretrained(  # Load the model from HuggingFace
        config.model_name,  # Model identifier
        quantization_config=bnb_config,  # Apply quantization config
        device_map="auto",  # Automatically map to devices (GPU/CPU)
        trust_remote_code=True  # Allow loading custom code
    )
    
    # Required for gradient checkpointing to work with LoRA
    model.config.use_cache = False  # Disable cache for gradient checkpointing
    
    # Prevents issues with tensor parallelism during training
    model.config.pretraining_tp = 1  # Set tensor parallelism to 1
    
    total_params = sum(p.numel() for p in model.parameters())  # Calculate total parameters
    print(f"Total parameters: {total_params:,}")  # Print total parameter count
    
    return model  # Return the loaded model

def load_tokenizer() -> PreTrainedTokenizer:
    """
    Loads and configures the tokenizer for the model.
    """
    print(f"Loading tokenizer: {config.model_name}")  # Print loading message
    tokenizer = AutoTokenizer.from_pretrained(  # Load tokenizer from HuggingFace
        config.model_name,  # Model identifier
        padding_side="right", # Important for Qwen models
        trust_remote_code=True  # Allow custom code
    )
    
    # Ensure pad_token is set (defaults to eos_token if missing)
    if tokenizer.pad_token is None:  # Check if pad token exists
        tokenizer.pad_token = tokenizer.eos_token  # Set pad token to EOS token
        
    return tokenizer  # Return the configured tokenizer

def apply_lora(model: PreTrainedModel) -> PeftModel:
    """
    Prepares the model for K-bit training and applies LoRA adapters.
    """
    # Enable gradient computation in 4-bit
    model = prepare_model_for_kbit_training(model)  # Prepare model for k-bit training
    
    lora_config = LoraConfig(  # Create LoRA configuration
        r=config.lora_r,  # Rank of LoRA
        lora_alpha=config.lora_alpha,  # Alpha scaling
        target_modules=config.lora_target_modules,  # Target modules for LoRA
        lora_dropout=config.lora_dropout,  # Dropout rate
        bias=config.lora_bias,  # Bias configuration
        task_type="CAUSAL_LM"  # Task type for causal language modeling
    )
    
    model = get_peft_model(model, lora_config)  # Apply LoRA to the model
    model.print_trainable_parameters()  # Print trainable parameters info
    
    return model  # Return the LoRA-adapted model

if __name__ == "__main__":  # Check if script is run directly
    # Test script - this will only work in an environment with CUDA and bitsandbytes installed (e.g. Google Colab)
    print("Testing model configuration...")  # Print test message
    bnb_cfg = get_bnb_config()  # Get quantization config
    model = load_model(bnb_cfg)  # Load model
    tokenizer = load_tokenizer()  # Load tokenizer
    model = apply_lora(model)  # Apply LoRA
    print("Success: Model and LoRA configuration complete.")  # Print success message
    print(f"Target model: {config.model_name}")  # Print target model name
