import torch
import sys
import os

print(f"Python: {sys.version}")
print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Version (Torch): {torch.version.cuda}")

if torch.cuda.is_available():
    print(f"Current Device: {torch.cuda.current_device()}")
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
else:
    print("Diagnostics:")
    try:
        # Try to force a CUDA call to see the low-level error
        torch.zeros(1).cuda()
    except Exception as e:
        print(f"Error when accessing CUDA: {e}")
        
print(f"PATH: {os.environ.get('PATH')}")
