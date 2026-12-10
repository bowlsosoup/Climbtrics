import numpy as np, sys

p = np.loadtxt(sys.argv[1], delimiter=",", comments=("[",))
x, y, z = p.T
D = np.c_[x*x, y*y, z*z, 2*x*y, 2*x*z, 2*y*z, 2*x, 2*y, 2*z]
v = np.linalg.lstsq(D, np.ones(len(p)), rcond=None)[0]
M = np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])
g = v[6:9]
c = -np.linalg.solve(M, g)                      # hard-iron offset
k = 1 + g @ np.linalg.solve(M, g)
w, V = np.linalg.eigh(M / k)
R = 50.0                                        # target field magnitude, uT
W = R * (V @ np.diag(np.sqrt(w)) @ V.T)         # soft-iron correction

q = (W @ (p - c).T).T
r = np.linalg.norm(q, axis=1)
print(f"before: |B| {np.linalg.norm(p,axis=1).min():.1f}..{np.linalg.norm(p,axis=1).max():.1f}")
print(f"after:  |B| {r.min():.1f}..{r.max():.1f} (std {r.std():.2f})")
print("constexpr float MAG_BIAS_UT[3] = {%.3ff, %.3ff, %.3ff};" % tuple(c))
print("constexpr float MAG_CORRECTION[3][3] = {")
for row in W: print("  {%.5ff, %.5ff, %.5ff}," % tuple(row))
print("};")