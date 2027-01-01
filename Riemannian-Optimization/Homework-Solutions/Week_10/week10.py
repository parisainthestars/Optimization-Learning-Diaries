# Week 10 - parallel transport on the sphere and on SO(d), and two transporters
import numpy as np
from scipy.linalg import expm

skew = lambda M: (M - M.T)/2
nm   = np.linalg.norm

# sphere: c(t) = cos(t)x + sin(t)v,  |v| = 1
def pt_sphere(x, v, t, u):
    return u - (v @ u)*(np.sin(t)*x + (1 - np.cos(t))*v)

def pt_points(x, y, u):                       # same map from the end points only (y != -x)
    return u - (y @ u)/(1 + x @ y)*(x + y)

# SO(d): c(t) = X expm(tO),  U = X W
def pt_so(X, O, t, U):
    E = expm(t*O/2)
    return X @ E @ X.T @ U @ E

left  = lambda X, Y, U: Y @ X.T @ U           # T of the exercise
right = lambda X, Y, U: U @ X.T @ Y
projT = lambda X, Y, U: Y @ skew(Y.T @ U)     # T' of the exercise

def chain(proj, c, t, u, N):                  # N small projections along c
    for k in range(1, N + 1): u = proj(c(k*t/N), u)
    return u

if __name__ == "__main__":
    rng = np.random.default_rng(1); d = 5; t = 1.3
    x = rng.standard_normal(d); x /= nm(x)
    v = rng.standard_normal(d); v -= (x @ v)*x; v /= nm(v)
    u = rng.standard_normal(d); u -= (x @ u)*x
    c = lambda s: np.cos(s)*x + np.sin(s)*v
    P = pt_sphere(x, v, t, u)
    print("sphere: two formulas", nm(P - pt_points(x, c(t), u)), " norm", abs(nm(P) - nm(u)), " tangent", abs(c(t) @ P))
    for N in (10, 100, 1000):
        print("  N = %4d projections, error %.2e" % (N, nm(chain(lambda y, w: w - (y @ w)*y, c, t, u, N) - P)))
    e = np.eye(3); w = e[1]
    for a, b in ((0, 1), (1, 2), (2, 0)): w = pt_points(e[a], e[b], w)
    print("octant loop: e2 ->", w)

    X = np.linalg.qr(rng.standard_normal((d, d)))[0]; X[:, 0] *= np.sign(np.linalg.det(X))
    O, W = skew(rng.standard_normal((d, d))), skew(rng.standard_normal((d, d)))
    c = lambda s: X @ expm(s*O); U = X @ W; P = pt_so(X, O, t, U)
    print("SO(5): norm", abs(nm(P) - nm(U)), " tangent", nm(c(t).T @ P + P.T @ c(t)))
    for N in (10, 100, 1000):
        print("  N = %4d projections, error %.2e" % (N, nm(chain(lambda Y, Z: Y @ skew(Y.T @ Z), c, t, U, N) - P)))
    print("|T - PT| = %.4f <= (t/2)|[O,W]| = %.4f" % (nm(left(X, c(t), U) - P), t/2*nm(O @ W - W @ O)))
    R = c(t).T @ X; r = np.linalg.eigvals(R); i, j = np.triu_indices(d, 1)
    B = [np.outer(np.eye(d)[a], np.eye(d)[b]) - np.outer(np.eye(d)[b], np.eye(d)[a]) for a, b in zip(i, j)]
    M = np.array([skew(R @ b)[i, j] for b in B]).T
    print("singular values of T' vs |r_i + r_j|/2:", nm(np.sort(np.linalg.svd(M)[1]) - np.sort(abs(r[i] + r[j])/2)))

    A1 = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0.]]); A2 = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0.]]); A3 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0.]])
    I = np.eye(3); n = nm(A1)
    print("SO(3), O = A3, U = A1:   t/pi   |T-PT|/|U|   |T'U|/|U|   |T'O|/|O|")
    for s in (1/2, 1, 2, 4):
        Y = expm(s*np.pi*A3); P = pt_so(I, A3, s*np.pi, A1)
        print("  %4.1f  %.4f  %.4f  %.4f" % (s, nm(left(I, Y, A1) - P)/n, nm(projT(I, Y, A1))/n, nm(projT(I, Y, A3))/n), " W err", nm(Y.T @ P - (np.cos(s*np.pi/2)*A1 - np.sin(s*np.pi/2)*A2)).round(12))
