import torch


print("=" * 60)
print("PYTORCH / GPU CHECK")
print("=" * 60)


# ============================================================
# 1. PYTORCH VERSION
# ============================================================

print("\nPyTorch version:")
print(torch.__version__)


# ============================================================
# 2. CUDA AVAILABLE?
# ============================================================

print("\nCUDA available:")

if torch.cuda.is_available():
    print("YES")
else:
    print("NO")


# ============================================================
# 3. GPU INFORMATION
# ============================================================

if torch.cuda.is_available():

    print("\nNumber of GPUs:")
    print(torch.cuda.device_count())

    print("\nGPU name:")
    print(torch.cuda.get_device_name(0))

    print("\nCUDA version used by PyTorch:")
    print(torch.version.cuda)


# ============================================================
# 4. TEST GPU COMPUTATION
# ============================================================

if torch.cuda.is_available():

    print("\nTesting GPU computation...")

    device = torch.device("cuda")

    x = torch.rand(3000, 3000).to(device)
    y = torch.rand(3000, 3000).to(device)

    z = torch.matmul(x, y)

    print("Matrix multiplication completed successfully.")

    print("\nTensor device:")
    print(z.device)


# ============================================================
# 5. FINAL RESULT
# ============================================================

print("\n" + "=" * 60)

if torch.cuda.is_available():

    print("SUCCESS: GPU IS READY FOR PYTORCH")

else:

    print("WARNING: CUDA GPU IS NOT AVAILABLE")

print("=" * 60)