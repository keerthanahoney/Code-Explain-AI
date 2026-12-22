
import torch

print("CODEEXPLAIN AI - GPU TEST")

print("PyTorch:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():

    print("GPU:", torch.cuda.get_device_name(0))

    a = torch.tensor([10, 20, 30], device="cuda")
    b = torch.tensor([1, 2, 3], device="cuda")

    result = a + b

    print("Addition:", result)
    print("Calculation Device:", result.device)

    print("GPU TEST SUCCESSFUL!")

else:
    print("GPU NOT AVAILABLE")
