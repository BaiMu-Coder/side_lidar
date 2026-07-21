import time
import torch

assert torch.cuda.is_available(), "CUDA 不可用"

device = torch.device("cuda:0")
torch.backends.cuda.matmul.allow_tf32 = True

duration = 3600*5  # 测试 60 秒
size = 10240    # 显存不够就改成 4096

a = torch.randn(size, size, device=device)
b = torch.randn(size, size, device=device)

start = time.time()
step = 0

while time.time() - start < duration:
    c = a @ b
    loss = c.mean()
    loss.backward() if c.requires_grad else None
    torch.cuda.synchronize()
    step += 1

print(f"Done. steps={step}, duration={time.time() - start:.1f}s")