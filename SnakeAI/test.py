
import torch

print("PyTorch version:", torch.__version__)
print("ROCm version:", torch.version.hip)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("\nGPU detected!")
    print("GPU name:", torch.cuda.get_device_name(0))

    # Test an actual calculation on the GPU
    device = torch.device("cuda")
    a = torch.rand(1000, 1000, device=device)
    b = torch.rand(1000, 1000, device=device)
    c = torch.matmul(a, b)

    print("Tensor device:", c.device)
    print("Calculation successful!")
else:
    print("\nGPU not detected. PyTorch will use CPU.")
