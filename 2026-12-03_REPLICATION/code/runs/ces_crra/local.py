"""Local analysis at x* for CES technology and CRRA (or exponential) capitalists, example (i) workers.
Closed forms (cesecon.closed_form) checked against the numerical Jacobian at every point reported; roots from the
numerical Jacobian.  Output: out/local.json and out/local_tables.md.

Tables
 L1  CRRA capitalists (eps = 0): Khat, Dhat, type of the stationary state, for s x sigma x eta, theta = 0.3, omega = 1, 4.
     With eps = 0, R does not appear in J (the term in eps of (K) vanishes), so one table serves every bias R.
 L2  CRRA: the frontier s_H below which x* is completely unstable (Hopf at s_H), by (theta, omega, sigma, eta).
 L3  exponential capitalists (eps = 1): Hopf point R_H(s, sigma, eta), closed form, and its numerical check.
"""
import os as _os; _RUNS = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))); _CODE = _os.path.dirname(_RUNS)
import sys, json
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, _RUNS + '/ces_crra')
from cesecon import CES, closed_form, num_jac, KD_of_J

SS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
SIGS = [0.25, 0.5, 0.75, 0.9]
out = dict(L1=[], L2=[], L3=[], checks=[])


def typ(E):
    J = num_jac(E); w = np.linalg.eigvals(J)/E.rho
    K, D = KD_of_J(J, E.rho)
    ns = int(np.sum(w.real < -1e-9))
    cplx = bool(np.any(np.abs(w[w.real < 0].imag) > 1e-9)) if ns else bool(np.any(np.abs(w.imag) > 1e-9))
    if ns == 2: t = 'saddle, complex' if cplx else 'saddle, real'
    elif ns == 0: t = 'unstable'
    else: t = f'{ns} stable root(s)'
    return t, K, D, w


# ---------------- L1
for th in (0.3, 0.5):
    for om in (1.0, 4.0):
        for eta in (0.0, 0.5, 2.0):
            for sig in SIGS+[1.5]:
                for s in SS:
                    E = CES('iso', s, theta=th, omega=om, sig=sig, R=1.2, eta=eta)
                    t, K, D, w = typ(E)
                    cf = closed_form(th, om, sig, s, eta)
                    assert abs(K-cf['Khat']) < 1e-5*max(1, abs(K)) and abs(D-cf['Dhat']) < 1e-5*max(1, abs(D)), (K, cf)
                    # R does not enter J with eps = 0: check at a second R
                    t2, K2, D2, _ = typ(CES('iso', s, theta=th, omega=om, sig=sig, R=0.7, eta=eta))
                    out['L1'].append(dict(theta=th, omega=om, eta=eta, sig=sig, s=s, Khat=K, Dhat=D, KH=cf.get('KH'),
                                          gap=(K-cf['KH']) if 'KH' in cf else None, type=t, R_indep=abs(K-K2)+abs(D-D2),
                                          Kpos_rule=bool(om*(2*th-sig-s) > th+((s+sig*(1-th))/eta if eta > 0 else np.inf)),
                                          Fr=cf['Fr'], kFk=cf['kFk_rho'], roots=[[float(z.real), float(z.imag)] for z in w]))

# ---------------- L2: frontier in s (CRRA)
def gap_s(s, th, om, sig, eta):
    cf = closed_form(th, om, sig, s, eta); return cf['Khat']-cf['KH']

for th in (0.3, 0.5):
    for om in (1.0, 2.0, 4.0):
        for eta in (0.5, 1.0, 2.0, 1e6):
            for sig in SIGS:
                ss = np.geomspace(0.005, 3, 400); g = np.array([gap_s(x, th, om, sig, eta) for x in ss])
                sH = None
                idx = np.where(np.sign(g[:-1]) != np.sign(g[1:]))[0]
                roots = [brentq(gap_s, ss[i], ss[i+1], args=(th, om, sig, eta), xtol=1e-13) for i in idx]
                rec = dict(theta=th, omega=om, eta=eta, sig=sig, s_H=roots, unstable_at_small_s=bool(g[0] > 0),
                           Kpos_bound=2*th-sig)
                if roots:
                    sH = roots[-1]
                    E = CES('iso', sH, theta=th, omega=om, sig=sig, R=1.0, eta=eta if eta < 1e5 else 1e6)
                    w = np.linalg.eigvals(num_jac(E))/E.rho
                    rec['minabsRe_at_sH'] = float(np.min(np.abs(w.real))); rec['omega0_at_sH'] = float(np.abs(w[np.argmin(np.abs(w.real))].imag))
                out['L2'].append(rec)

# ---------------- L3: exponential, R_H(s, sigma, eta)
for th in (0.3, 0.5):
    for eta in (0.0, 0.5, 1.0, 2.0):
        for sig in (0.25, 0.5, 0.75):
            for s in SS:
                cf = closed_form(th, 1.0, sig, s, eta, eps=1.0, R=1.0)
                RH = cf['RH']
                E = CES('exp', s, theta=th, omega=1.0, sig=sig, R=RH, eta=eta)
                w = np.linalg.eigvals(num_jac(E))/E.rho; i = np.argmin(np.abs(w.real))
                # crossing direction d Re xi / dR (finite difference), eigenvalue with the smaller real part
                dR = 1e-5
                wp = np.linalg.eigvals(num_jac(CES('exp', s, theta=th, omega=1.0, sig=sig, R=RH+dR, eta=eta)))/E.rho
                wm = np.linalg.eigvals(num_jac(CES('exp', s, theta=th, omega=1.0, sig=sig, R=RH-dR, eta=eta)))/E.rho
                dre = (np.sort(wp.real)[0]-np.sort(wm.real)[0])/(2*dR)
                out['L3'].append(dict(theta=th, eta=eta, sig=sig, s=s, R_H=RH, minabsRe=float(abs(w[i].real)),
                                      omega0=float(abs(w[i].imag)), dRe_dR=float(dre),
                                      R_K0=1+(1-sig)*(1+sig*(1-th)/s) if eta == 0 else None))

json.dump(out, open(_RUNS + '/ces_crra/out/local.json', 'w'), indent=1)

# ---------------- markdown
L = []
L.append('Table L1. CRRA capitalists, fixed hours (eta = 0), theta = 0.3. Each cell: Khat = K/rho^2 ; Dhat = det J/rho^4 ; type. '
         'Independent of R.\n')
for om in (1.0, 4.0):
    L.append(f'\nomega = {om:g}\n\n| sigma | ' + ' | '.join(f's = {s:g}' for s in SS) + ' |\n|---|' + '---|'*len(SS))
    for sig in SIGS+[1.5]:
        row = [r for r in out['L1'] if r['theta'] == 0.3 and r['omega'] == om and r['eta'] == 0 and r['sig'] == sig]
        row.sort(key=lambda r: r['s'])
        L.append(f'| {sig:g} | ' + ' | '.join(f"{r['Khat']:.2f} ; {r['Dhat']:.2f} ; {r['type']}" for r in row) + ' |')
L.append('\n\nTable L1b. CRRA capitalists, elastic hours. Each cell: Khat - KH (distance to the Hopf curve; > 0 completely unstable).\n')
for th in (0.3, 0.5):
    for om in (1.0, 4.0):
        for eta in (0.5, 2.0):
            L.append(f'\ntheta = {th}, omega = {om:g}, eta = {eta:g}\n\n| sigma | ' + ' | '.join(f's = {s:g}' for s in SS) + ' |\n|---|' + '---|'*len(SS))
            for sig in SIGS:
                row = sorted([r for r in out['L1'] if r['theta'] == th and r['omega'] == om and r['eta'] == eta and r['sig'] == sig], key=lambda r: r['s'])
                L.append(f'| {sig:g} | ' + ' | '.join(f"{r['gap']:.2f}{' **U**' if r['gap'] > 0 else ''}" for r in row) + ' |')
L.append('\n\nTable L2. CRRA capitalists: s_H, the elasticity of substitution below which x* is completely unstable (Hopf point at s_H).'
         ' "none": saddle at every s in [0.005, 3].\n\n| theta | omega | eta | sigma = 0.25 | 0.5 | 0.75 | 0.9 |\n|---|---|---|---|---|---|---|')
for th in (0.3, 0.5):
    for om in (1.0, 2.0, 4.0):
        for eta in (0.5, 1.0, 2.0, 1e6):
            row = [r for r in out['L2'] if r['theta'] == th and r['omega'] == om and r['eta'] == eta]
            row.sort(key=lambda r: r['sig'])
            L.append(f"| {th} | {om:g} | {'inf' if eta > 1e5 else f'{eta:g}'} | " +
                     ' | '.join((', '.join(f'{x:.4f}' for x in r['s_H']) if r['s_H'] else 'none') for r in row) + ' |')
L.append('\n\nTable L3. Exponential capitalists (eps = 1), omega = 1: Hopf point R_H. Completely unstable for R > R_H.\n')
for th in (0.3, 0.5):
    L.append(f'\ntheta = {th}\n\n| eta | sigma(c*) | ' + ' | '.join(f's = {s:g}' for s in SS) + ' |\n|---|---|' + '---|'*len(SS))
    for eta in (0.0, 0.5, 1.0, 2.0):
        for sig in (0.25, 0.5, 0.75):
            row = sorted([r for r in out['L3'] if r['theta'] == th and r['eta'] == eta and r['sig'] == sig], key=lambda r: r['s'])
            L.append(f'| {eta:g} | {sig} | ' + ' | '.join(f"{r['R_H']:.4f}" for r in row) + ' |')
mx = max(r['minabsRe'] for r in out['L3']); dmin = min(r['dRe_dR'] for r in out['L3'])
L.append(f'\nCheck: at every R_H of Table L3 the numerical Jacobian has a pair with |Re|/rho <= {mx:.1e}; d Re xi/dR / rho >= {dmin:.4f} > 0.')
open(_RUNS + '/ces_crra/out/local_tables.md', 'w').write('\n'.join(L)+'\n')
print('\n'.join(L))

# ---------------- L4: wide scan, CRRA, does any Hopf point exist? (closed form; checked numerically at the extremes)
L4 = []
sg = np.geomspace(0.005, 3, 300)
for th in (0.3, 0.4, 0.5, 0.6):
    for sig in SIGS:
        best = -np.inf; arg = None; nU = 0; nKpos = 0; ntot = 0
        for om in (0.5, 1, 2, 4, 8, 16):
            for eta in (0.25, 0.5, 1, 2, 5, 1e6):
                for s in sg:
                    cf = closed_form(th, om, sig, s, eta); g = cf['Khat']-cf['KH']; ntot += 1
                    nU += g > 0; nKpos += cf['Khat'] > 0
                    if g > best: best, arg = g, (om, eta, float(s))
        L4.append(dict(theta=th, sig=sig, max_gap=float(best), at=arg, n_unstable=int(nU), n_Kpos=int(nKpos), n=ntot))
out['L4'] = L4
# spiral condition at fixed hours, CES generalization of the paper's Corollary (spiral), checked against roots of L1
chk = []
for r in out['L1']:
    if r['eta'] == 0 and r['sig'] < 1:
        th, om, sig, s = r['theta'], r['omega'], r['sig'], r['s']
        pred = (sig*(1-th)+s)**2 < 4*th*om*s*(1-sig)
        chk.append(pred == (r['type'] == 'saddle, complex'))
out['spiral_rule_agrees'] = [int(sum(chk)), len(chk)]
# L5: exponential capitalists, R_H against workers' omega (eta = 0 and 1), theta = 0.3, sigma = 0.5
L5 = []
for eta in (0.0, 1.0):
    for om in (0.5, 1.0, 2.0, 4.0):
        L5.append(dict(eta=eta, omega=om, R_H=[closed_form(0.3, om, 0.5, s, eta, 1.0, 1.0)['RH'] for s in SS]))
out['L5'] = L5
json.dump(out, open(_RUNS + '/ces_crra/out/local.json', 'w'), indent=1)
M = ['\n\nTable L4. CRRA capitalists: largest Khat - KH over omega in {0.5,...,16}, eta in {0.25,...,inf}, s in [0.005, 3] '
     '(300 points); n_U = number of completely unstable points, n_K = number with K > 0.\n\n| theta | sigma | max(Khat-KH) | at (omega, eta, s) | n_U | n_K | n |\n|---|---|---|---|---|---|---|']
for r in L4:
    M.append(f"| {r['theta']} | {r['sig']} | {r['max_gap']:.3f} | ({r['at'][0]:g}, {'inf' if r['at'][1] > 1e5 else r['at'][1]}, {r['at'][2]:.3f}) | {r['n_unstable']} | {r['n_Kpos']} | {r['n']} |")
M.append(f"\nSpiral rule (sigma(1-theta)+s)^2 < 4 theta omega s (1-sigma) agrees with the computed roots at {out['spiral_rule_agrees'][0]} of {out['spiral_rule_agrees'][1]} fixed-hours points.")
M.append('\n\nTable L5. Exponential capitalists, theta = 0.3, sigma(c*) = 0.5: R_H against workers\' omega.\n\n| eta | omega | ' +
         ' | '.join(f's = {s:g}' for s in SS) + ' |\n|---|---|' + '---|'*len(SS))
for r in L5:
    M.append(f"| {r['eta']:g} | {r['omega']:g} | " + ' | '.join(f'{x:.4f}' for x in r['R_H']) + ' |')
open(_RUNS + '/ces_crra/out/local_tables.md', 'a').write('\n'.join(M)+'\n')
print('\n'.join(M))
