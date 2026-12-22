import numpy as np, torch
from scipy.constants import mu_0
MU0 = mu_0
def wait_torch(log10rho, thk, freqs):
    """Recursão de Wait em PyTorch (diferenciável). log10rho (B,N) TOPO→BASE; thk (N-1,) em m; freqs (F,) Hz → Z complexo (B,F), convenção padrão (fase +45° no semi-espaço). Calcula em float64."""
    rho = 10.0**log10rho.to(torch.float64)
    w = 2*np.pi*torch.as_tensor(freqs, dtype=torch.float64); iwm = (1j*w*MU0)[None, None, :]
    q = torch.sqrt(iwm/rho[:, :, None]); z = iwm/q                                                           # (B,N,F)
    t = torch.exp(-2*q[:, :-1, :]*torch.as_tensor(thk, dtype=torch.float64)[None, :, None]); th = (1 - t)/(1 + t)   # tanh estável para |q h| grande
    Z = z[:, -1, :]
    for j in range(rho.shape[1]-2, -1, -1):
        zj, tj = z[:, j, :], th[:, j, :]; Z = zj*(Z + zj*tj)/(zj + Z*tj)
    return Z
