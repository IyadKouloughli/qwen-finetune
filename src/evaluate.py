import os  # Import os module for file system operations
import torch  # Import PyTorch for tensor operations and model handling
from peft import PeftModel  # Import PeftModel for loading LoRA adapters
from transformers import AutoModelForCausalLM, AutoTokenizer  # Import model and tokenizer classes
from config import config  # Import configuration settings
from model_utils import get_bnb_config, load_model, load_tokenizer  # Import utility functions for model loading

def load_finetuned_model():
    """
    Loads the base model in 4-bit and attaches the trained LoRA adapter.
    Returns (model, tokenizer).
    """
    if not os.path.exists(config.final_adapter_dir):  # Check if the adapter directory exists
        raise FileNotFoundError(  # Raise error if adapter not found
            f"Finetuned adapter not found at {config.final_adapter_dir}. "
            "Please run `python src/train.py` first."
        )

    print("Loading base model in 4-bit...")  # Print loading message
    bnb_config = get_bnb_config()  # Get BitsAndBytes configuration for quantization
    base_model = load_model(bnb_config)  # Load the base model with quantization
    tokenizer = load_tokenizer()  # Load the tokenizer

    print(f"Loading LoRA adapter from {config.final_adapter_dir}...")  # Print adapter loading message
    model = PeftModel.from_pretrained(  # Load the LoRA adapter onto the base model
        base_model,
        config.final_adapter_dir,
        torch_dtype=torch.float16,  # Use float16 for efficiency
        device_map="auto"  # Automatically map to available devices
    )
    
    model.eval()  # Set model to evaluation mode
    return model, tokenizer  # Return the loaded model and tokenizer

def generate_response(model, tokenizer, instruction: str, max_new_tokens: int = 256) -> str:
    """
    Formats the prompt, generates a response, and returns only the generated text.
    """
    # Alpaca template formatting
    prompt = f"### Instruction:\n{instruction}\n\n### Response:\n"  # Format the instruction into Alpaca template
    
    inputs = tokenizer(prompt, return_tensors="pt")  # Tokenize the prompt
    input_ids = inputs["input_ids"].to(model.device)  # Move input IDs to model's device
    
    with torch.no_grad():  # Disable gradient computation for inference
        outputs = model.generate(  # Generate response using the model
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,  # Limit the number of new tokens
            temperature=0.1,  # Low temperature for deterministic output
            do_sample=True,  # Enable sampling
            pad_token_id=tokenizer.eos_token_id  # Set pad token
        )
    
    # Slice the output to get only the newly generated tokens
    generated_ids = outputs[0][input_ids.shape[1]:]  # Extract generated tokens after input
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)  # Decode to text
    
    return response.strip()  # Return the stripped response

def run_evaluation(model, tokenizer) -> None:
    """
    Runs the model on a set of test coding prompts.
    """
    test_prompts = [  # Define a list of test prompts
        "Write a Python function that takes a list of integers and returns the sum of all even numbers.",
        "Write a SQL query to find the top 5 customers by total order value.",
        "Explain what a decorator is in Python and write a simple example.",
        "Write a JavaScript function to debounce another function.",
        "Fix this Python code:\ndef add(a, b)\n    return a + b"
    ]
    
    print("\n" + "="*50)  # Print separator
    print("STARTING MODEL EVALUATION")  # Print evaluation start message
    print("="*50 + "\n")  # Print separator
    
    for i, prompt in enumerate(test_prompts, 1):  # Iterate over test prompts
        print(f"Test Case {i}:")  # Print test case number
        print(f"Prompt: {prompt}")  # Print the prompt
        print("-" * 20)  # Print separator
        
        response = generate_response(model, tokenizer, prompt)  # Generate response for the prompt
        
        print(f"Response:\n{response}")  # Print the response
        print("\n" + "="*50 + "\n")  # Print separator

def main() -> None:
    """
    Main evaluation pipeline.
    """
    try:  # Try to execute the evaluation
        model, tokenizer = load_finetuned_model()  # Load the finetuned model
        run_evaluation(model, tokenizer)  # Run the evaluation
        print("Evaluation complete.")  # Print completion message
    except Exception as e:  # Catch any exceptions
        print(f"Error during evaluation: {e}")  # Print error message

if __name__ == "__main__":  # Check if script is run directly
    main()  # Execute main function
