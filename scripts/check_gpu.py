import time
import numpy
import torch

print("torch:", torch.__version__, "| cuda:", torch.version.cuda)
print("available:",torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))

torch.set_float32_matmul_precision("high")
x = torch.randn(8192,8192, device="cuda")
for _ in range(3):
    x @ x
torch.cuda.synchronize()

t= time.perf_counter()
for _ in range(20):
    x @ x
torch.cuda.synchronize()
dt = time.perf_counter() - t

print(f"{20*2*8192**3 / dt / 1e12:.1f} TFLOP/s")