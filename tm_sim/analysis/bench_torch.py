import time
import numpy as np
import torch

print(torch.__version__, torch.__config__.parallel_info().splitlines()[:6])
print("mkldnn", torch.backends.mkldnn.is_available(), "openmp", torch.backends.openmp.is_available())
for th in (1, 4):
    torch.set_num_threads(th)
    net = torch.nn.Sequential(torch.nn.Linear(157, 256), torch.nn.Tanh(), torch.nn.Linear(256, 256), torch.nn.Tanh(), torch.nn.Linear(256, 12))
    x = torch.randn(10, 157)
    with torch.no_grad():
        for _ in range(50):
            net(x)
        t0 = time.time()
        for _ in range(2000):
            net(x)
    print(f"threads {th}: raw mlp fwd {(time.time()-t0)/2000*1e6:.0f} us")
    xb = torch.randn(1024, 157)
    t0 = time.time()
    for _ in range(50):
        net(xb).sum().backward()
    print(f"threads {th}: fwd+bwd batch1024 {(time.time()-t0)/50*1e3:.1f} ms")
torch.set_flush_denormal(True)
W1, W2 = np.random.randn(157, 256).astype(np.float32), np.random.randn(256, 256).astype(np.float32)
xn = np.random.randn(10, 157).astype(np.float32)
t0 = time.time()
for _ in range(2000):
    np.tanh(np.tanh(xn @ W1) @ W2)
print(f"numpy fwd {(time.time()-t0)/2000*1e6:.0f} us")
