#!/usr/bin/env python3
"""Tests of formulas in "Free fields and the monogamy of mutual information for arbitrary regions" (paper/main.tex).
These are tests in floating point numbers, not proofs. Each check has a control, a wrong statement that it has to reject.
Needs numpy only. Prints one RESULT line at the end; exit code 1 if a check fails."""
import sys
from math import gamma, pi, sqrt, log
import numpy as np

bad = 0
def check(name, ok, text, control=None):
    """control: True if the wrong statement was rejected"""
    global bad
    good = bool(ok) and control is not False
    bad += not good
    print(("ok      " if good else "FAILED  ") + name + ": " + text + ("" if control is None else "; control rejected: " + str(bool(control))))

rng = np.random.default_rng(7)
gl = np.polynomial.legendre.leggauss

# ---------- 1. bosons: I <= 17 |Xh|_1 log(1/(1-theta))/theta ----------
def omega(n): return np.kron(np.eye(n), np.array([[0, 1.], [-1, 0]]))
def s_bose(mu):
    n = len(mu)//2
    v = np.sort(np.abs(np.linalg.eigvals(1j*np.linalg.solve(omega(n), mu)).real))[::2] - .5
    v = np.maximum(v, 1e-300); return float(np.sum((v+1)*np.log(v+1) - v*np.log(v)))
def inv_sqrt(M):
    w, U = np.linalg.eigh(M); return (U*w**-.5) @ U.T
def expm(M):
    M = M/64.; R = np.eye(len(M)); T = R.copy()
    for j in range(1, 25): T = T @ M/j; R = R+T
    for _ in range(6): R = R @ R
    return R
best = 0
for _ in range(800):
    H = rng.normal(size=(8, 8)); H = H+H.T
    Sy = expm(omega(4) @ H*rng.choice([.02, .1, .3]))
    th = .5 + rng.choice([1e-4, 1e-2, .3, 3])*rng.exponential(size=4)
    mu = (Sy*np.repeat(th, 2)) @ Sy.T
    A, B, X = mu[:4, :4], mu[4:, 4:], mu[:4, 4:]
    s = np.linalg.svd(inv_sqrt(A) @ X @ inv_sqrt(B), compute_uv=False)
    best = max(best, (s_bose(A)+s_bose(B)-s_bose(mu))/(s.sum()*log(1/(1-s[0]))/s[0]))
check("1 bosons", best <= 17, "800 random states of 2+2 modes, largest I/(|Xh|_1 log(1/(1-theta))/theta) = %.3f, bound 17" % best, best > .2)

# ---------- 2. fermions: I <= 4 |X|_1 ----------
def s_fermi(C):
    e = np.clip(np.linalg.eigvalsh(C), 1e-15, 1-1e-15); return float(-(e*np.log(e)+(1-e)*np.log(1-e)).sum())
best = 0
for _ in range(2000):
    n1, n2 = rng.integers(1, 5, 2); m = n1+n2
    U = np.linalg.qr(rng.normal(size=(m, m))+1j*rng.normal(size=(m, m)))[0]
    e = rng.random(m)**rng.choice([.1, 1, 6]) if rng.random() < .6 else (rng.random(m) < .5)*1.
    S = (U*e) @ U.conj().T
    x = np.linalg.svd(S[:n1, n1:], compute_uv=False).sum()
    if x > 1e-9: best = max(best, (s_fermi(S[:n1, :n1])+s_fermi(S[n1:, n1:])-s_fermi(S))/x)
check("2 fermions", best <= 4, "2000 random quasi-free states, largest I/|X|_1 = %.4f, bound 4" % best, best > 1)

# ---------- 3. clusters: I_3(X:Y:Z) >= sum of I_3 of the clusters - 5 delta ----------
worst = 1e9; plain = 1e9
for _ in range(1500):
    H = np.zeros((6, 6), complex)
    for k in (0, 3):
        G = rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)); H[k:k+3, k:k+3] = 2*(G+G.conj().T)
    G = rng.normal(size=(6, 6))+1j*rng.normal(size=(6, 6)); H += rng.choice([.03, .1, .3])*(G+G.conj().T)
    w, V = np.linalg.eigh(H); S = (V/(1+np.exp(w))) @ V.conj().T
    s = lambda idx: s_fermi(S[np.ix_(idx, idx)])
    i3 = lambda x, y, z: s(x)+s(y)+s(z)-s(x+y)-s(x+z)-s(y+z)+s(x+y+z)
    delta = s([0, 1, 2])+s([3, 4, 5])-s([0, 1, 2, 3, 4, 5])
    d = i3([0, 3], [1, 4], [2, 5])-i3([0], [1], [2])-i3([3], [4], [5])
    worst = min(worst, d+5*delta); plain = min(plain, d)
check("3 clusters", worst >= -1e-10, "1500 random states of two clusters, least I_3 - sum + 5 delta = %.2e" % worst, plain < -1e-6)

# ---------- 4. plates, Maxwell field, D = 3, flat vacuum ----------
# kappa(u) = (1-u^2)^3 on the unit disc, transform 96 pi J_4(k)/k^4; f = (35/32)(1-(z/w)^2)^3/w
th = (np.arange(600)+.5)*pi/600
def j4(x): return np.cos(4*th[None, :]-np.outer(x, np.sin(th))).mean(1)
k = np.exp(np.linspace(log(1e-3), log(150), 2000)); dk = k*(log(150)-log(1e-3))/1999
kap2 = (96*pi*np.where(k < .3, (1-k**2/20+k**4/960)/384, j4(k)/k**4))**2
xg, wg = gl(80)
def fhat(q): return (np.cos(np.outer(q, xg)) @ (wg*(1-xg**2)**3))*35/32
kz = np.exp(np.linspace(log(1e-3), log(1e6), 2600)); dkz = kz*(log(1e6)-log(1e-3))/2599
root = np.sqrt(k[None, :]**2+kz[:, None]**2)
v_normal = ((2*pi*k*dk*kap2*k**2)[None, :]/(2*root)).sum(1)
v_other = ((2*pi*k*dk*kap2)[None, :]*(kz[:, None]**2+k[None, :]**2/2)/(2*root)).sum(1)
def var(w, v):
    q = w*kz; sel = q < 60; return 2*(dkz[sel]*fhat(q[sel])**2*v[sel]).sum()/(2*pi)**3
y = np.linspace(0, 9, 1200); dy = y[1]
def C(t):   # covariance of two discs at distance t along z
    x = np.outer(k, np.cosh(y))*t; K0 = (np.exp(-x)*dy).sum(1)-np.exp(-x[:, 0])*dy/2
    return float((2*pi*k*dk*kap2*k**2*K0).sum()/(2*pi)**3)
far = C(40.)*pi**2*40.**4/(pi/4)**2
step = var(1/4096., v_normal)-var(1/2048., v_normal)
grid = np.linspace(1.4, 3.6, 45); Cg = np.log([C(t) for t in grid])
Cint = lambda t: np.exp(np.interp(t, grid, Cg))
prof = wg*(1-xg**2)**3*35/32
def total(N, v):
    w = 1/(4.*N); z = (np.arange(N)+.5)/N
    c = (Cint(3+.5*xg[None, :]-z[:, None])*prof).sum(1); r2 = c**2/(var(w, v)*var(.5, v_normal))
    return float((-.5*np.log(1-r2)).sum())
S = {N: total(N, v_normal) for N in (16, 64, 256, 1024)}
S2 = {N: total(N, v_other) for N in (16, 1024)}
check("4a correlation", abs(far-1) < .02, "covariance at distance 40 over its asymptotic value 1/(pi^2 t^4): %.4f" % far, abs(2*far-1) > .02)
check("4b variance", abs(step-.6*log(2)) < 2e-3, "halving the thickness adds %.5f, expected (3/5) log 2 = %.5f" % (step, .6*log(2)), var(1/4096., v_other)/var(1/2048., v_other) > 3)
check("4c plates", all(S[4*N] > 2.5*S[N] for N in (16, 64, 256)), "sum of the informations, N = 16, 64, 256, 1024: "+" ".join("%.3e" % S[N] for N in S)+"; times log(4N)/N: "+" ".join("%.2e" % (S[N]*log(4*N)/N) for N in S), S2[1024] < S2[16])

# ---------- 5. linear gravity in three dimensions ----------
eps = np.zeros((3, 3, 3))
for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): eps[a, b, c] = 1; eps[a, c, b] = -1
def cot(q, h, quarter=.25):
    qh = h @ q; R = .5*(-np.outer(q, qh)-np.outer(qh, q)+q@q*h+np.outer(q, q)*np.trace(h))
    s = R-quarter*np.trace(R)*np.eye(3); return 1j*np.einsum('ikl,k,lj->ij', eps, q, s)
err = 0; wrong = 0
for _ in range(50):
    q = rng.normal(size=3); h = rng.normal(size=(3, 3)); h = h+h.T; xi = rng.normal(size=3)
    c = cot(q, h); err = max(err, abs(c-c.T).max(), abs(np.trace(c)), abs(q @ c).max(), abs(cot(q, np.eye(3))).max(), abs(cot(q, np.outer(q, xi)+np.outer(xi, q))).max())
    back = 2j*np.einsum('ikl,k,lj->ij', eps, q, c)/(q@q)**2; err = max(err, abs(cot(q, back)-c).max()/abs(c).max())
    c = cot(q, h, 0.); wrong = max(wrong, abs(c-c.T).max())
check("5a Cotton", err < 1e-10, "symmetric, trace free, divergence free, invariant, inverted on such tensors: largest error %.1e" % err, wrong > .1)
err = 0
for D in (3, 4, 5):
    q = rng.normal(size=D); t = rng.normal(size=D); t -= q*(t@q)/(q@q); t /= sqrt(t@t); P = np.eye(D)-np.outer(q, q)/(q@q)
    M = np.outer(t, t); M = M-P*np.trace(M)/(D-1); err = max(err, abs((M*M).sum()-(1-1/(D-1))))
lap = lambda s, h: (lambda f: sum(f(a, b)*c for a, b, c in ((0, 0, 20.), (h, 0, -8.), (-h, 0, -8.), (0, h, -8.), (0, -h, -8.), (h, h, 2.), (h, -h, 2.), (-h, h, 2.), (-h, -h, 2.), (2*h, 0, 1.), (-2*h, 0, 1.), (0, 2*h, 1.), (0, -2*h, 1.)))/h**4)(lambda a, b: 1/(a*a+b*b+s*s))
v = lap(1.5, .02)*1.5**6
check("5b gravitons", err < 1e-12 and abs(v-64) < .2, "norm of the projected tensor 1-1/(D-1), error %.1e; s^6 times the correlation: %.3f, expected 64" % (err, v), abs(v-32) > .2)

# ---------- 6. the ball: chi_D, second moment, coefficient of two far balls ----------
def KE(r):
    a = np.ones_like(r); b = np.sqrt((1-r)*(1+r)); c = r.copy(); s = c**2/2; p = 1.
    for _ in range(9): a, b, c = (a+b)/2, np.sqrt(a*b), (a-b)/2; s = s+p*c**2; p *= 2
    K = pi/(2*a); return K, K*(1-s)
g, w = gl(400); g = (g+1)/2; w = w/2; r = 1-g**3; K, Ell = KE(r)
direct = 8/pi**2*float((w*3*g**2*(K-Ell)**2/r).sum())
tau = np.linspace(0, 80, 4001); dt = tau[1]; tw = np.full(4001, dt); tw[0] = tw[-1] = dt/2
s = np.linspace(-5, 5, 1001); ds = s[1]-s[0]; cosm = np.cos(np.outer(s, tau))
def dens(D):
    chi = np.ones(len(tau))
    for i, t in enumerate(tau[1:], 1):
        h = t/2; chi[i] = D*(w*np.exp((D-1)*(np.log(np.sinh(h*g))-np.log(np.sinh(h))))).sum()*h/np.sinh(h)
    return cosm @ (tw*chi)/pi
a, b = np.meshgrid(s, s)
with np.errstate(all='ignore'): Nk = pi*(a-b)*np.cosh(pi*a)*np.cosh(pi*b)/np.sinh(pi*(a-b))
np.fill_diagonal(Nk, np.cosh(pi*s)**2)
T = {}; k4 = {}
for D in (1, 2, 3, 4):
    d = dens(D); T[D] = float((d*np.tanh(pi*s)**2).sum()*ds); k4[D] = float(d @ Nk @ d)*ds*ds
def printed(D):
    c = gamma((D+1)/2)/pi**((D+1)/2); vol = pi**(D/2)/gamma(D/2+1); return sqrt(pi)*gamma(D+1)/(2*gamma(D+1.5)*c*c*vol*vol)
err = max(abs(k4[D]/printed(D)-1) for D in k4)
check("6a second moment", abs(direct-4/pi**2) < 1e-7 and abs(T[2]-direct) < 1e-6 and abs(T[1]-1/3) < 1e-6, "disc, from elliptic integrals %.8f, from chi_2 %.8f, 4/pi^2 = %.8f; line %.8f; D = 3, 4: %.4f %.4f" % (direct, T[2], 4/pi**2, T[1], T[3], T[4]), abs(T[2]-1/3) > .05)
check("6b two far balls", err < 1e-4, "D = 1..4 against the printed coefficient (1704.03692, eq. (96)), largest relative error %.1e" % err, abs(k4[2]/printed(3)-1) > .05)
ratio = lambda d: pi*gamma(d/2)*gamma(d+.5)/(3*2**(d-1)*gamma((d+1)/2)**3)
err = max(abs(pi**2/6/k4[D]/ratio(D+1)-1) for D in (2, 3, 4))
check("6c plates over balls", err < 1e-4, "D = 2, 3, 4: %.4f %.4f %.4f, against 2105.11464, eq. (146), largest relative error %.1e" % (*(pi**2/6/k4[D] for D in (2, 3, 4)), err), abs(pi**2/6/k4[1]-1) < 1e-4)

# ---------- 7. the flow of the ball solves its differential equation ----------
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1., -1]).astype(complex)
alph = {1: [np.eye(1, dtype=complex)], 2: [s1, s2], 3: [np.kron(s3, m) for m in (s1, s2, s3)]}
def flow(D, tau, x, v, shift=0., lin=False):
    al = alph[D]; c, s_ = np.cosh(tau/2), np.sinh(tau/2); r2 = x@x; N = c*c-r2*s_*s_
    ax = sum(x[i]*al[i] for i in range(D)); f = v
    if lin: f = (x[0]/N)*v-((1-r2)*s_*c/N)*(al[0] @ v)     # data x_1 v, solution x_1 v - t alpha_1 v
    return (c*np.eye(len(v))+s_*ax) @ f*N**(-(D+1)/2+shift)
def defect(D, shift, lin):
    m = 0; h = 1e-5
    for _ in range(20):
        x = rng.normal(size=D); x *= rng.random()*.9/sqrt(x@x); v = rng.normal(size=len(alph[D][0]))+0j; t = rng.normal()
        F = lambda t, x: flow(D, t, x, v, shift, lin)
        left = (F(t+h, x)-F(t-h, x))/(2*h); e = np.eye(D)*h
        right = -.5*(1-x@x)*sum(alph[D][i] @ (F(t, x+e[i])-F(t, x-e[i])) for i in range(D))/(2*h)+.5*sum(x[i]*alph[D][i] for i in range(D)) @ F(t, x)
        m = max(m, abs(left-right).max()/abs(F(t, x)).max())
    return m
e1 = max(defect(D, 0., lin) for D in (1, 2, 3) for lin in (False, True)); e2 = min(defect(D, .5, False) for D in (1, 2, 3))
check("7 flow of the ball", e1 < 1e-6, "D = 1, 2, 3, data v and x_1 v: largest defect %.1e" % e1, e2 > 1e-3)

# ---------- 8. both signs far from a disc, D = 2, and none on a line ----------
n = 512; q = np.fft.fftfreq(n)*n; KX, KY = np.meshgrid(q, q, indexing='ij'); Kn = np.hypot(KX, KY); Kn[0, 0] = 1
Bk = (KX+1j*KY)/Kn; Bk[0, 0] = 0; ker = np.fft.ifft2(Bk); tg, wt = gl(60); tg = (tg+1)/2; wt = wt/2
def measure(c, sv): return np.array([(c/(1-t*t*np.minimum(sv, 1)**2)).sum() for t in tg])
def Phi(mask):
    p = np.argwhere(mask); d = p[:, None, :]-p[None, :, :]; U, sv, V = np.linalg.svd(ker[d[..., 0] % n, d[..., 1] % n]); o = np.ones(len(p))
    return measure((np.abs(V @ o)**2+np.abs(U.conj().T @ o)**2)/2, sv)
gx = np.arange(n); GX, GY = np.meshgrid(gx, gx, indexing='ij')
disc = lambda a, b, R: np.hypot(GX-a, GY-b) < R
rect = lambda a, b, l1, l2: (GX >= a) & (GX < a+l1) & (GY >= b) & (GY < b+l2)
Pd = Phi(disc(200.5, 200.5, 13.)); G = lambda P: float((wt*P*Pd).sum())
one = G(Phi(disc(100.5, 100.5, 7.))); two = G(Phi(disc(100.5, 100.5, 7.) | disc(115.5, 100.5, 7.))); a1 = (2*one-two)/(2*one)
one = G(Phi(rect(100, 100, 36, 5))); two = G(Phi(rect(100, 100, 36, 5) | rect(100, 106, 36, 5))); a2 = (2*one-two)/(2*one)
n1 = 8192; q = np.fft.fftfreq(n1)*n1; sg = np.sign(q); sg[n1//2] = 0; k1 = np.fft.ifft(sg)
def Phi1(p):
    e, V = np.linalg.eigh(k1[(p[:, None]-p[None, :]) % n1]); return measure(np.abs(V.conj().T @ np.ones(len(p)))**2, np.abs(e))
P1 = Phi1(np.arange(300)); i1, i2 = np.arange(150), np.arange(160, 310)
u, v_, z_ = (float((wt*Phi1(p)*P1).sum()) for p in (i1, i2, np.concatenate([i1, i2]))); a0 = (u+v_-z_)/(u+v_)
check("8 both signs", a1 > .01 and a2 < -.03, "I_3 over the sum, third region a far disc: two discs side by side %+.4f, two parallel strips %+.4f, two intervals on a line %+.4f" % (a1, a2, a0), abs(a0) < .004)

print("RESULT ALL CHECKS PASSED" if not bad else "RESULT %d CHECKS FAILED" % bad)
sys.exit(1 if bad else 0)
