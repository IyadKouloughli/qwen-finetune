import os  # Import os for file operations
import torch  # Import PyTorch
import huggingface_hub  # Import HuggingFace Hub utilities
from transformers import AutoModelForCausalLM, AutoTokenizer  # Import model and tokenizer
from peft import PeftModel  # Import PEFT model
from config import config  # Import configuration

def check_adapter_exists() -> None:
    """
    Checks that the final adapter directory exist and contains required files.
    """
    config_path = os.path.join(config.final_adapter_dir, "adapter_config.json")  # Path to config file
    if not os.path.exists(config.final_adapter_dir) or not os.path.exists(config_path):  # Check existence
        raise FileNotFoundError(  # Raise error if not found
            f"Final adapter not found at {config.final_adapter_dir}. "
            "Please run `python src/train.py` first."
        )

def authenticate() -> None:
    """
    Authenticates with the Hugging Face Hub.
    """
    token = os.environ.get("HF_TOKEN")  # Get token from environment
    if token:  # If token exists
        # Silent login if token is in environment
        huggingface_hub.login(token=token)  # Login with token
    else:  # If no token
        # Interactive login
        huggingface_hub.login()  # Interactive login
    print("Authenticated with HuggingFace Hub.")  # Print success

def push(model, tokenizer) -> None:
    """
    Pushes the model and tokenizer to the Hugging Face Hub.
    """
    print(f"Pushing adapter to Hub: {config.hub_model_id}...")  # Print pushing message
    model.push_to_hub(config.hub_model_id)  # Push model to Hub
    tokenizer.push_to_hub(config.hub_model_id)  # Push tokenizer to Hub
    print(f"Push complete. View your model at: https://huggingface.co/{config.hub_model_id}")  # Print completion

def main() -> None:
    """
    Main pipeline for pushing the trained adapter to Hugging Face Hub.
    """
    # 1. Verification
    check_adapter_exists()  # Check if adapter exists
    
    if not config.push_to_hub:  # Check if push is enabled
        print(f"WARNING: The `push_to_hub` setting in config.py is currently set to {config.push_to_hub}.")  # Print warning
        print("Please set `push_to_hub = True` in config.py to proceed.")  # Print instruction
        return  # Exit if not enabled

    # 2. Authentication
    authenticate()  # Authenticate with Hub

    # 3. Loading
    # We load WITHOUT quantization for pushing because quantized models 
    # cannot be pushed directly as PeftModels to the Hub in this manner.
    print(f"Loading base model ({config.model_name}) in FP16...")  # Print loading message
    base_model = AutoModelForCausalLM.from_pretrained(  # Load base model
        config.model_name,  # Model name
        torch_dtype=torch.float16,  # Use FP16
        device_map="auto",  # Auto device mapping
        trust_remote_code=True  # Trust remote code
    )
    
    print(f"Attaching adapters from {config.final_adapter_dir}...")  # Print attaching message
    model = PeftModel.from_pretrained(  # Load PEFT model
        base_model,  # Base model
        config.final_adapter_dir,  # Adapter directory
        device_map="auto"  # Auto device mapping
    )
    
    print(f"Loading tokenizer from {config.final_adapter_dir}...")  # Print tokenizer loading
    tokenizer = AutoTokenizer.from_pretrained(config.final_adapter_dir)  # Load tokenizer

    # 4. Push
    push(model, tokenizer)  # Push to Hub
    print("Push complete.")  # Print completion

if __name__ == "__main__":  # Check if run directly
    main()  # Execute main
