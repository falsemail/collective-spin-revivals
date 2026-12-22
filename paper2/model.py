"""Independent total-J kernel for the second-paper detuning investigation.

N is total particle number (even); each beam has N/2 spin-1/2 particles.
H = J^2/N - 2 delta J_Az, up to an irrelevant scalar, in M=0.
The initial mass product state has negative A polarization.
No imported first-paper dynamics or fitted coefficients are used.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import kv


def prefix_initial(n: int, k: int):
    """Return normalized prefix and exact-form tail probability.

The tail telescopes: sum_{J>=K} w_J = prod_{r=0}^{K-1}(L-r)/(L+r+1).
The product is evaluated in logarithms; the algebraic identity is exact.
"""
    if n < 2 or n % 2 or not 1 <= k <= n//2+1:
        raise ValueError("Need even N>=2 and 1<=K<=N/2+1")
    length = n//2
    w = np.empty(k)
    w[0] = 1/(length+1)
    for j in range(1, k):
        w[j] = w[j-1] * (2*j+1)/(2*j-1) * (length-j+1)/(length+j+1)
    if k == length+1:
        tail = 0.0
    else:
        r = np.arange(k, dtype=float)
        tail = float(np.exp(np.sum(np.log1p(-(2*r+1)/(length+r+1)))))
    psi = (-1.)**np.arange(k)*np.sqrt(w)
    psi /= np.linalg.norm(psi)
    initial_distance = math.sqrt(2*tail/(1+math.sqrt(1-tail)))
    return psi, tail, initial_distance


def j_az_links(n: int, indices):
    j = np.asarray(indices, dtype=float)
    return .5*j*np.sqrt(((n/2+1)**2-j*j)/(4*j*j-1))


def continuum_amplitude(x, s=0.):
    """Historical conjecture, not assumed proven by this implementation."""
    a = 1+1j*np.asarray(s)/2
    if x == 0:
        return 1/a
    b = 1j*np.pi*x*x/16
    return 2*np.sqrt(b/a)*kv(1, 2*np.sqrt(a*b))


def second_order_energy(n, j):
    j = np.asarray(j, dtype=float)
    return n*(4*j*j+4*j+n*n+4*n)/(8*(2*j-1)*(2*j+3))


class JModel:
    def __init__(self, n, delta, k=None, driver="stevd"):
        self.n, self.delta = int(n), float(delta)
        self.k = n//2+1 if k is None else min(int(k), n//2+1)
        self.j = np.arange(self.k, dtype=float)
        self.d = self.j*(self.j+1)/n
        self.b = j_az_links(n, self.j[1:])
        self.off = -2*self.delta*self.b
        self.psi0, self.tail, self.initial_distance = prefix_initial(n, self.k)
        self.boundary_link = (
            -2*self.delta*float(j_az_links(n, self.k))
            if self.k < n//2+1 else 0.)
        self.e, self.v = eigh_tridiagonal(self.d, self.off, lapack_driver=driver)
        self.c = self.v.T@self.psi0
        # Algebraic Galerkin residual including omitted boundary.
        # Chunking avoids several extra K-by-K allocations.
        residual_norms = np.empty(self.k)
        for start in range(0, self.k, 64):
            end = min(start+64, self.k)
            block = self.v[:, start:end]
            r = self.d[:, None]*block-block*self.e[start:end]
            r[:-1] += self.off[:, None]*block[1:]
            r[1:] += self.off[:, None]*block[:-1]
            residual_norms[start:end] = np.sqrt(
                np.sum(r*r, axis=0)+(self.boundary_link*block[-1])**2)
        self.residual_rate = float(np.dot(abs(self.c), residual_norms))
        self.coefficient_norm_error = float(abs(np.dot(self.c, self.c)-1))

    def state_bound(self, horizon):
        return self.initial_distance+abs(horizon)*self.residual_rate

    def amplitude(self, times):
        times = np.atleast_1d(times)
        # Overlap with the actual full initial state, not its normalized prefix.
        return math.sqrt(1-self.tail)*(np.exp(-1j*np.outer(times, self.e))@(self.c**2))

    def fidelity(self, times):
        return abs(self.amplitude(times))**2

    def states(self, times):
        return (self.v@(self.c[:, None]*np.exp(-1j*np.outer(self.e, times)))).T

    def conversion(self, times):
        psi = self.states(times)
        return .5+4/self.n*np.sum(self.b*np.real(psi[:, :-1].conj()*psi[:, 1:]), axis=1)

    def phase_weight_diagnostics(self, offsets):
        """Diagnostic decompositions, using the computed eigensystem as data.

Not an a priori prediction: true perturbed weights/energies enter some columns.
Ordering of tridiagonal eigenvalues labels continuation from delta=0.
        """
        times = np.pi*self.n+np.asarray(offsets)
        q = self.c**2
        w = self.psi0**2
        shift = self.e-self.d
        second = self.delta**2*second_order_energy(self.n, self.j)
        clean = np.exp(-1j*np.outer(np.asarray(offsets), self.d))
        exact_phase = clean*np.exp(-1j*np.outer(times, shift))
        approx_phase = clean*np.exp(-1j*np.outer(times, second))
        return {
            "F_true_weight_true_energy": abs(exact_phase@q)**2,
            "F_clean_weight_true_energy": abs(exact_phase@w)**2,
            "F_true_weight_second_energy": abs(approx_phase@q)**2,
            "F_clean_weight_second_energy": abs(approx_phase@w)**2,
        }

    def record(self, horizon):
        return dict(N=self.n, delta=self.delta, K=self.k, full_dimension=self.n//2+1,
                    initial_tail=self.tail, initial_distance=self.initial_distance,
                    residual_rate=self.residual_rate,
                    state_bound=self.state_bound(horizon),
                    fidelity_bound=min(1., 2*self.state_bound(horizon)),
                    coefficient_norm_error=self.coefficient_norm_error,
                    arithmetic_note="Exact-arithmetic bound evaluated in ordinary floating point, not interval-certified")


def mass_basis_reference(n, delta, times):
    """Full independent mass basis: no CG coefficients or J-basis operator."""
    spin = n/4
    m = np.arange(-spin, spin+1)
    d = -2*m*m/n-2*delta*m+n/8
    off = (spin-m[:-1])*(spin+m[:-1]+1)/n
    e, v = eigh_tridiagonal(d, off)
    coeff = v[0]
    phase = np.exp(-1j*np.outer(e, np.atleast_1d(times)))
    states = (v@(coeff[:, None]*phase)).T
    return dict(F=abs(states[:, 0])**2,
                q=abs(states)**2@((1+4*m/n)/2),
                norm=np.sum(abs(states)**2, axis=1))
