"""Week 5: RGD on S x S (max x'My) and on St(n,p) (min tr X'AX)."""
import numpy as np

def rgd_spheres(M, x, y, a, tol=1e-8, kmax=100000):
    H = []
    for k in range(kmax):
        My = M @ y
        Mx = M.T @ x
        s = x @ My                      # s = f(x, y)
        gx = My - s * x                 # grad f(x, y) = (gx, gy)
        gy = Mx - s * y
        g = np.sqrt(gx @ gx + gy @ gy)
        H.append((x, y, s, g))
        if g <= tol: break
        x = x + a * gx; x = x / np.linalg.norm(x)
        y = y + a * gy; y = y / np.linalg.norm(y)
    return x, y, s, k, H

def polar(Z):
    U, s, Wt = np.linalg.svd(Z, False)
    return U @ Wt

def rgd_stiefel(A, X, a0, ls=False, tol=1e-6, kmax=100000):
    H, trials = [], 0
    for k in range(kmax):
        AX = A @ X
        S = X.T @ AX                    # f(X) = tr S
        G = 2 * (AX - X @ S)            # grad f(X)
        g2 = np.sum(G * G)
        H.append((np.trace(S), np.sqrt(g2)))
        if np.sqrt(g2) <= tol: break
        a = a0
        Y = polar(X - a * G); trials += 1
        while ls and np.trace(S) - np.trace(Y.T @ A @ Y) < 1e-4 * a * g2:
            a = a / 2
            Y = polar(X - a * G); trials += 1
        X = Y
    return X, k, trials, H

if __name__ == "__main__":
    r = np.random.default_rng(0); nm = np.linalg.norm
    M = r.normal(size=(30, 20)); x = r.normal(size=30); x /= nm(x); y = r.normal(size=20); y /= nm(y)
    sv = np.linalg.svd(M, compute_uv=False); print("sigma", sv[:3], "|M|_F", nm(M), "s2/s1", sv[1]/sv[0])
    for name, a in (("1/|M|F", 1/nm(M)), ("1/(2 s1)", .5/sv[0]), ("1/s1", 1/sv[0]), ("1.05*2/(s1+s2)", 2.1/(sv[0]+sv[1])),("0.99*2/(s1+s2)", 1.98/(sv[0]+sv[1]))):
        X, Y, s, k, H = rgd_spheres(M, x, y, a, kmax=20000)
        q = max(abs(1-a*(sv[0]-sv[1])), abs(1-a*(sv[0]+sv[1]))); g = [h[3] for h in H]; i = int(len(g)*.7)
        print(f"{name:16s} a={a:.4f} k={k} err={s-sv[0]:.1e} q={q:.5f} q_meas={(g[i+10]/g[i])**.1 if i+10<len(g) else 0:.5f}")
    n, p = 20, 4; A = r.normal(size=(n, n)); A = (A + A.T)/2; X0 = np.linalg.qr(r.normal(size=(n, p)))[0]
    l = np.linalg.eigvalsh(A); gap, sp = l[p]-l[p-1], l[-1]-l[0]; fs = l[:p].sum(); print("gap", gap, "spread", sp, "|A|F", nm(A), "f*", fs)
    for name, a in (("1/(4|A|F)", .25/nm(A)), ("1/(2|A|F)", .5/nm(A)), ("1/(gap+spread)", 1/(gap+sp)), ("0.99/spread", .99/sp), ("1.05/spread", 1.05/sp)):
        X, k, t, H = rgd_stiefel(A, X0, a, kmax=20000); q = max(abs(1-2*a*gap), abs(1-2*a*sp)); g = [h[1] for h in H]; i = int(len(g)*.7)
        print(f"{name:16s} a={a:.4f} k={k} err={H[-1][0]-fs:.1e} q={q:.5f} q_meas={(g[i+10]/g[i])**.1 if i+10<len(g) else 0:.5f}")
    for a0 in (10., 1., .1):
        X, k, t, H = rgd_stiefel(A, X0, a0, ls=True); print("LS a0", a0, "k", k, "trials", t, "err", H[-1][0]-fs)
    e=[];
    for _ in range(20):
        X, k, t, H = rgd_stiefel(A, np.linalg.qr(r.normal(size=(n, p)))[0], .5/nm(A)); e.append(H[-1][0]-fs)
    print("20 starts max err", max(e))
