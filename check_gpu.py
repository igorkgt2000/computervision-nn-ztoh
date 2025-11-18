#denne fil checker bare hurtigt om GPU virker ordentligt

import torch

print("=" * 70)
print("GPU CHECK")
print("=" * 70)

print(f"\nPython version: {torch.__version__}")
print(f"PyTorch version: {torch.__version__}")

if torch.cuda.is_available():
    print(f"\nCUDA er tilgængelig")
    print(f"   CUDA version: {torch.version.cuda}")
    print(f"   Antal GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"\n   GPU {i}:")
        print(f"   - Navn: {torch.cuda.get_device_name(i)}")
        print(f"   - Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
    
    print(f"\nTester GPU med simpel operation...")
    try:
        x = torch.rand(1000, 1000).cuda()
        y = torch.rand(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print(f"   GPU test success - Resultat shape: {z.shape}")
    except Exception as e:
        print(f"   GPU test failed: {e}")
else:
    print(f"\nCUDA er IKKE tilgængelig")
    print(f"   Træning vil køre på CPU (meget langsommere)")
    print(f"\n   Hvis du har en NVIDIA GPU:")
    print(f"   1. Installer CUDA toolkit fra nvidia.com")
    print(f"   2. Installer PyTorch med CUDA: https://pytorch.org/get-started/locally/")

print("\n" + "=" * 70)
