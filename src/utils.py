import os  # Import os for file operations
import time  # Import time for timing
import logging  # Import logging for logging
import functools  # Import functools for decorators
import torch  # Import PyTorch
from typing import Dict, Any, Callable  # Import type hints

def setup_logging(name: str = "finetune") -> logging.Logger:
    """
    Creates and returns a logger with a standardized format.
    Format: [YYYY-MM-DD HH:MM:SS] LEVEL — message
    """
    logger = logging.getLogger(name)  # Get logger instance
    logger.setLevel(logging.INFO)  # Set logging level to INFO
    
    # Create console handler and set level to info
    handler = logging.StreamHandler()  # Create stream handler
    handler.setLevel(logging.INFO)  # Set handler level
    
    # Create formatter
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s — %(message)s', 
                                datefmt='%Y-%m-%d %H:%M:%S')  # Create formatter
    
    # Add formatter to handler
    handler.setFormatter(formatter)  # Set formatter on handler
    
    # Add handler to logger
    if not logger.handlers:  # Check if handlers exist
        logger.addHandler(handler)  # Add handler to logger
        
    return logger  # Return the logger

def print_gpu_memory() -> None:
    """
    Prints the current allocated and reserved VRAM in MB for each CUDA device.
    """
    if torch.cuda.is_available():  # Check if CUDA is available
        for i in range(torch.cuda.device_count()):  # Iterate over devices
            allocated = torch.cuda.memory_allocated(i) / (1024 * 1024)  # Get allocated memory in MB
            reserved = torch.cuda.memory_reserved(i) / (1024 * 1024)  # Get reserved memory in MB
            print(f"GPU {i}: Allocated VRAM: {allocated:.2f} MB, Reserved VRAM: {reserved:.2f} MB")  # Print memory info
    else:  # If no GPU
        print("No GPU detected.")  # Print no GPU message

def count_parameters(model: torch.nn.Module) -> Dict[str, Any]:
    """
    Calculates and prints the total and trainable parameters of a model.
    """
    total_params = sum(p.numel() for p in model.parameters())  # Calculate total parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # Calculate trainable parameters
    trainable_pct = (trainable_params / total_params) * 100 if total_params > 0 else 0  # Calculate percentage
    
    results = {  # Create results dict
        "total": total_params,  # Total params
        "trainable": trainable_params,  # Trainable params
        "trainable_pct": round(trainable_pct, 4)  # Percentage
    }
    
    print(f"Total Parameters: {total_params:,}")  # Print total
    print(f"Trainable Parameters: {trainable_params:,}")  # Print trainable
    print(f"Trainable %: {results['trainable_pct']}%")  # Print percentage
    
    return results  # Return results

def timer(func: Callable) -> Callable:
    """
    A decorator that measures and prints the execution time of a function.
    """
    @functools.wraps(func)  # Preserve function metadata
    def wrapper(*args, **kwargs):  # Wrapper function
        start_time = time.time()  # Record start time
        result = func(*args, **kwargs)  # Call the function
        elapsed = time.time() - start_time  # Calculate elapsed time
        print(f"[timer] {func.__name__} completed in {elapsed:.2f}s")  # Print elapsed time
        return result  # Return the result
    return wrapper  # Return the wrapper

def check_drive_mounted(drive_path: str = "/content/drive/MyDrive") -> bool:
    """
    Checks if Google Drive is mounted at the specified path.
    """
    is_mounted = os.path.exists(drive_path)  # Check if path exists
    if is_mounted:  # If mounted
        print(f"Google Drive is mounted at: {drive_path}")  # Print mounted message
    else:  # If not mounted
        print(f"Google Drive is NOT mounted at: {drive_path}")  # Print not mounted message
    return is_mounted  # Return mount status
