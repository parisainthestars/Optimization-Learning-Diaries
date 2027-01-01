# Week 8 - Riemannian Newton on SO(d),  f(Q) = ||AQ - QB||^2,  A, B symmetric
# a tangent vector U = Q W is stored as the skew matrix W
import numpy as np, time

skew = lambda M: (M - M.T)/2
f    = lambda A, B, Q: np.linalg.norm(A @ Q - Q @ B)**2

def grad(A, B, Q):                      # grad f(Q) = Q * grad(A, B, Q)
    P = Q.T @ A @ Q
    return -4*skew(P @ B)

def hess(A, B, Q):                      # Hess f(Q)[Q W] = Q * H(W)
    P = Q.T @ A @ Q
    S = P @ B + B @ P
    return lambda W: 2*skew(S @ W - 2*P @ W @ B)

def retr(Q, W):                         # Cayley retraction
    I = np.eye(len(Q))
    return Q @ np.linalg.solve(I - W/2, I + W/2)

# coordinates in the orthonormal basis  Q (e_i e_j' - e_j e_i')/sqrt(2),  i < j
def vec(W):
    return np.sqrt(2)*W[np.triu_indices(len(W), 1)]

def mat(x, d):
    W = np.zeros((d, d)); W[np.triu_indices(d, 1)] = x/np.sqrt(2)
    return W - W.T

def Hmat(A, B, Q):                      # n x n matrix of the Hessian, entry by entry
    P = Q.T @ A @ Q; S = P @ B + B @ P
    d = len(Q); I = np.eye(d); i, j = np.triu_indices(d, 1)
    a = lambda M, r, c: M[np.ix_(r, c)]
    return (a(I,j,j)*a(S,i,i) + a(I,i,i)*a(S,j,j) - a(I,j,i)*a(S,i,j) - a(I,i,j)*a(S,j,i)
            - 2*(a(P,i,i)*a(B,j,j) + a(B,i,i)*a(P,j,j) - a(P,i,j)*a(B,j,i) - a(B,i,j)*a(P,j,i)))

# three solvers for  Hess f(Q)[U] = -grad f(Q)
def direct(A, B, Q):
    return mat(np.linalg.solve(Hmat(A, B, Q), -vec(grad(A, B, Q))), len(Q)), 1

def gd(A, B, Q, tol=1e-6, kmax=300000):
    H = hess(A, B, Q); b = -grad(A, B, Q)
    U = 0*b; r = b; k = 0
    while np.linalg.norm(r) > tol*np.linalg.norm(b) and k < kmax:
        q = H(r); t = np.sum(r*r)/np.sum(r*q)
        U = U + t*r; r = r - t*q; k += 1
    return U, k

def cg(A, B, Q, tol=1e-6, kmax=300000):
    H = hess(A, B, Q); b = -grad(A, B, Q)
    U = 0*b; r = b; p = r; rr = np.sum(r*r); k = 0
    while np.sqrt(rr) > tol*np.linalg.norm(b) and k < kmax:
        q = H(p); a = rr/np.sum(p*q)
        U = U + a*p; r = r - a*q
        s = np.sum(r*r); p = r + (s/rr)*p; rr = s; k += 1
    return U, k

def rgd(A, B, Q, c=0.1, kmax=200000):   # until |grad| <= c*lmin(Hess), so |Newton step| <= c
    t = 1/(8*np.linalg.norm(A, 2)*np.linalg.norm(B, 2))
    for k in range(kmax):
        if k % 10 == 0 and np.linalg.norm(grad(A, B, Q)) <= c*np.linalg.eigvalsh(Hmat(A, B, Q))[0]: break
        Q = retr(Q, -t*grad(A, B, Q))
    return Q, k

def newton(A, B, Q, solve, tol=1e-12, kmax=60):
    h = [np.linalg.norm(grad(A, B, Q))]
    while h[-1] > tol and len(h) <= kmax:
        Q = retr(Q, solve(A, B, Q)[0]); h.append(np.linalg.norm(grad(A, B, Q)))
    return Q, h

def rand_sym(d, rng):
    A = rng.standard_normal((d, d)); return A + A.T

def rand_rot(d, rng):
    Q, R = np.linalg.qr(rng.standard_normal((d, d))); Q = Q*np.sign(np.diag(R))
    if np.linalg.det(Q) < 0: Q[:, 0] *= -1
    return Q

if __name__ == "__main__":
    rng = np.random.default_rng(1); d = 10
    A, B = rand_sym(d, rng), rand_sym(d, rng)
    best = np.sum((np.linalg.eigvalsh(A) - np.linalg.eigvalsh(B))**2)
    Q0 = rand_rot(d, rng)
    # derivative checks along the Cayley curve
    W = skew(rng.standard_normal((d, d))); t = 1e-5
    fd = (f(A, B, retr(Q0, t*W)) - f(A, B, retr(Q0, -t*W)))/(2*t)
    print("gradient check", abs(fd/np.sum(W*grad(A, B, Q0)) - 1))
    t = 1e-3
    fd = (f(A, B, retr(Q0, t*W)) - 2*f(A, B, Q0) + f(A, B, retr(Q0, -t*W)))/t**2
    print("Hessian check ", abs(fd/np.sum(W*hess(A, B, Q0)(W)) - 1))
    Q, k = rgd(A, B, Q0)
    print("RGD steps:", k, " lmin(Hess) = %.2f" % np.linalg.eigvalsh(Hmat(A, B, Q))[0])
    for name, s in (("direct", direct), ("cg", cg), ("gd", gd)):
        Qs, h = newton(A, B, Q, s, 1e-11)
        print("%-7s" % name, " ".join("%.1e" % x for x in h), "  f - f* = %.1e" % (f(A, B, Qs) - best))
    Qs, h = newton(A, B, Q0, direct, 1e-11)
    ev = np.linalg.eigvalsh(Hmat(A, B, Qs))
    print("Newton from Q0: |grad| = %.1e, f - f* = %.1f, negative eigenvalues of Hess: %d of %d" % (h[-1], f(A, B, Qs) - best, (ev < 0).sum(), len(ev)))
