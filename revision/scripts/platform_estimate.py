"""Illustrative first-revival signal for an ideal, uniform cavity-spin model."""
import json
from pathlib import Path
import numpy as np

n = 100
kappa = -2.7
collective_rate_hz = 1000.0  # design parameter g/(2*pi)
j = np.arange(n // 2 + 1)
l = n // 2
w = np.empty(l + 1)
w[0] = 1 / (l + 1)
w[1:] = w[0] * np.cumprod((2*j[1:]+1)/(2*j[1:]-1)*(l-j[1:]+1)/(l+j[1:]+1))
psi = (-1.0)**j * np.sqrt(w)
b = j[1:]/2 * np.sqrt(((l+1)**2-j[1:]**2)/(4*j[1:]**2-1))
u = -2*kappa*b/n
eig, vectors = np.linalg.eigh(np.diag(j*(j+1)) + np.diag(u, 1) + np.diag(u, -1))
weights = (vectors.T @ psi)**2
z = np.expm1(-1j*np.pi*(eig-j*(j+1)))
loss = float(weights @ np.abs(z)**2 - abs(weights @ z)**2)
results = dict(N=n, kappa=kappa, loss=loss,
               assumed_collective_rate_hz=collective_rate_hz,
               revival_seconds=n/(2*collective_rate_hz),
               field_coefficient_hz=kappa*collective_rate_hz/n**2,
               trials_for_10_percent_relative_se=int(np.ceil((1-loss)/(.1**2*loss))))
out = Path(__file__).resolve().parents[1] / "data" / "platform_estimate.json"
out.write_text(json.dumps(results, indent=2) + "\n")
print(out.read_text())
