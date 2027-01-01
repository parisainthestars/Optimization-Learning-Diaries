"""Riemannian gradient descent for  min x'Ax  on the unit sphere (Exercise 1, questions 7-8)."""
import numpy as np

def rgd(A, x, eta=None, tol=1e-8, kmax=100000):
    if eta is None:
        eta = 1 / (2 * np.sqrt(2) * np.linalg.norm(A))   # safe step: 2*eta*(lmax - lmin) <= 1
    hist = []
    for k in range(kmax):
        Ax = A @ x
        rho = x @ Ax                 # f(x)
        r = Ax - rho * x             # grad f(x) = 2 r
        hist.append((x.copy(), rho, np.linalg.norm(r)))
        if np.linalg.norm(r) <= tol:
            break
        x = x - 2 * eta * r
        x = x / np.linalg.norm(x)    # retraction
    return x, rho, k, hist

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    d = 50
    A = rng.normal(size=(d, d)); A = (A + A.T) / 2
    x0 = rng.normal(size=d); x0 /= np.linalg.norm(x0)
    x, rho, k, _ = rgd(A, x0)
    print("iterations", k, " f(x) =", rho, " smallest eigenvalue =", np.linalg.eigvalsh(A)[0])
