import torch
import sys

print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
else:
    print("WARNING: CUDA is NOT available. Training will be extremely slow on CPU.")
    print("Please install PyTorch with CUDA support:")
    print("pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
