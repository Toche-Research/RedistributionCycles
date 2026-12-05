"""Produces every number, table and figure of the paper.

Run from anywhere; the paths below are resolved from this file's own location:

    python3 scripts/run_all.py

Writes, all paths relative to code/:

    out/figures/fig_plane.pdf      Figure 1, the Dockner--Feichtinger plane
    out/figures/fig_cross.pdf      Figure 2, the pass-through against the threshold the frontier needs
    out/figures/fig_map.pdf        Figure 3, real against complex roots in the (sigma, omega) plane
    out/figures/fig_frontier.pdf   Figure 4, the instability frontiers against the Frisch elasticity
        out/figures/fig_subs.pdf       Figure 5, the critical ratio with subsistence capitalists
    out/figures/fig_paths.pdf      Figure 6, optimal paths from a capital stock below its target
    out/figures/fig_cycle.pdf      Figure 7, periodic orbits near the Hopf bifurcation
    out/figures/fig_amplitude.pdf  Figure 8, the amplitude and the duration against the elasticity
    out/figures/fig_regimes.pdf    NOT IN THE PAPER: the three regimes in the (capital, tax) plane
    out/figures/fig_tradeoff.pdf   NOT IN THE PAPER: the regions in the (eta, welfare ratio) plane
    out/tables/tbl_iso.tex       the body of Table 1, the isoelastic baseline
    out/tables/tbl_sub.tex       the body of Table 2, the critical ratio with subsistence capitalists
    out/tables/tbl_cara.tex      the body of Table 3, the exponential calibration
    out/macros/numbers.tex          every number quoted in the text, as LaTeX macros
    out/data/numbers.json          the same results in full precision, for inspection

Only the PDF of each figure is written. The table files hold table bodies and macro definitions, not whole tables;
the paper inputs them. The whole run takes a few minutes, most of it in Figure 6.
"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, ROOT)
import numpy as np
from scipy.integrate import solve_ivp
from rediscycles.model import make_economy
from rediscycles.analysis import (stats_separable, stats_cd, stats_exogenous, kappa_d, hopf_margin, region, roots,
                         stable_pair, complex_condition_exogenous, ratio_hopf, fr_hopf, kappa_hopf,
                         period_hopf)
from rediscycles.dynamics import linear_path, nonlinear_path, path_details, eigen, hopf_in_parameter, periodic_orbit_branch
from rediscycles import style
import matplotlib.pyplot as plt

OUT = os.path.join(ROOT, 'out')
FIG = os.path.abspath(os.path.join(ROOT, 'out', 'figures'))
TAB = os.path.abspath(os.path.join(ROOT, 'out', 'tables'))
# Machine-readable output goes in out/data; text reports stay in out/.
DAT = os.path.abspath(os.path.join(ROOT, 'out', 'data'))
MAC = os.path.abspath(os.path.join(ROOT, 'out', 'macros'))   # generated macro definitions
for d in (OUT, FIG, TAB, DAT, MAC):
    os.makedirs(d, exist_ok=True)
style.setup()
BLUE, ORANGE, AQUA, INK, INK2, DO = style.BLUE, style.ORANGE, style.AQUA, style.INK, style.INK2, style.DARKORANGE
LB = style.LABELBOX
HATCH_EDGE = '#b9b8b4'   # the hatching that marks the regions of the Dockner-Feichtinger plane

# ----------------------------------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------------------------------
RHO = 0.04
BASE = dict(theta=0.3, sigma=0.25, omega=4.0)                # isoelastic baseline (spiral with exogenous labour)
KLS = dict(theta=0.3, sigma=0.5, omega=1.0, ratio=1.9107)    # CARA calibration, Kemp--Long--Shimomura's ratio
ALT_THETA = 0.4                                              # the second capital share drawn in Figures 3 and 4
ETAS = [0.25, 0.5, 1.0, 2.0]
PATH_RATIO = 0.9                                             # pi u'(c*)/m* along the saddle paths of Figure 5
macros = {}
numbers = {}


def fmt(x, nd=3):
    """A number as a fixed-point string with nd decimals, the form every macro is written in."""
    return f'{x:.{nd}f}'


def macro(name, val):
    """Record one LaTeX macro. All of them are written out together by write_macros at the end."""
    macros[name] = val


def fmt_pow(x, nd=0):
    """A small number as LaTeX, e.g. 4e-10 -> 4\\times10^{-10}."""
    s = f'{x:.{nd}e}'
    mant, expo = s.split('e')
    return f'{mant}\\times10^{{{int(expo)}}}'


def cls_name(code):
    """The words printed in the region column of Tables 1 and 3, from the short code returned by
    rediscycles.analysis.region."""
    return {'i': 'saddle, real roots', 'ii': 'saddle, complex roots', 'iv': 'completely unstable',
            'v': 'one-dimensional stable manifold'}[code]


def kd_iso(eta, th, om, sig):
    """kappa and d for isoelastic capitalists at Frisch elasticity eta, example (i). eta = 0 means
    labour is exogenous, which is the limit of the same formulas and is handled separately."""
    st = stats_exogenous(th, om) if eta == 0 else stats_separable(th, om, eta)
    return kappa_d(st, sig)


def kd_cara(eta, th, om, sig, ratio):
    """kappa and d for exponential capitalists, for whom eps = 1 and the welfare weight enters through
    ratio = pi u'(c*)/m*. sig is sigma(c*), the elasticity of marginal utility at the stationary
    state."""
    st = stats_exogenous(th, om) if eta == 0 else stats_separable(th, om, eta)
    return kappa_d(st, sig, eps=1.0, ratio=ratio)


# ----------------------------------------------------------------------------------------------
# Table 1: isoelastic baseline and the Cobb--Douglas-in-leisure example, across eta / phi
# ----------------------------------------------------------------------------------------------
def table_iso():
    """Table 1: the local dynamics of the isoelastic baseline as the labour-supply response varies,
    across the Frisch elasticity in example (i) and across the leisure weight in example (ii). Also
    records the damping ratio and period of the complex pair, and the Frisch elasticity at which the
    roots turn real, as macros."""
    th, sig, om = BASE['theta'], BASE['sigma'], BASE['omega']
    rows = []
    for eta in [0.0] + ETAS + [np.inf]:
        kap, d = kd_iso(0 if eta == 0 else (1e12 if eta == np.inf else eta), th, om, sig)
        st = stats_exogenous(th, om) if eta == 0 else stats_separable(th, om, 1e12 if eta == np.inf else eta)
        sp = stable_pair(kap, d)
        lab = 'exogenous' if eta == 0 else ('$\\infty$' if eta == np.inf else f'{eta:g}')
        rows.append((lab, st['Fr'], -st['kFk'], kap, d, region(kap, d), sp))
    rows_cd = []
    for phi in [0.5, 1.0, 2.0, 4.0]:
        st = stats_cd(th, om, phi)
        kap, d = kappa_d(st, sig)
        sp = stable_pair(kap, d)
        rows_cd.append((f'{phi:g}', st['Fr'], -st['kFk'], kap, d, region(kap, d), sp))

    def line(lab, Fr, kFk, kap, d, reg, sp):
        if sp is None:
            rootstr = '--'
        elif abs(sp[0].imag) > 1e-9:
            rootstr = f'${sp[0].real:.3f} \\pm {abs(sp[0].imag):.3f}i$'
        else:
            rootstr = f'${sp[0].real:.3f}$, ${sp[1].real:.3f}$'
        return f'{lab} & ${Fr:.3f}$ & ${kFk:.3f}$ & ${kap:.2f}$ & ${d:.2f}$ & {cls_name(reg)} & {rootstr} \\\\\n'

    s = '% generated by code/scripts/run_all.py; do not edit\n'
    s += '\\begin{tblr}{lcccccl}\n\\toprule\n'
    s += '& $F_r$ & $-kF_k/\\rho$ & $K/\\rho^2$ & $\\det J/\\rho^4$ & Dockner--Feichtinger region & stable roots$/\\rho$ \\\\\n\\midrule\n'
    s += '\\SetCell[c=7]{l} \\emph{Example (i): separable preferences, Frisch elasticity $\\eta$} & & & & & & \\\\\n'
    for r in rows:
        s += line(*r)
    s += '\\midrule\n\\SetCell[c=7]{l} \\emph{Example (ii): Cobb--Douglas in consumption and leisure, leisure weight $\\varphi$} & & & & & & \\\\\n'
    for r in rows_cd:
        s += line(*r)
    s += '\\bottomrule\n\\end{tblr}\n'
    with open(os.path.join(TAB, 'tbl_iso.tex'), 'w') as f:
        f.write(s)
    numbers['table_iso'] = [(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows + rows_cd]
    # damping ratio and period of the stable pair
    for lab, Fr, kFk, kap, d, reg, sp in rows:
        key = {'exogenous': 'Exog', '0.25': 'A', '0.5': 'B', '1': 'C', '2': 'D', '$\\infty$': 'Inf'}[lab]
        if sp is not None and abs(sp[0].imag) > 1e-9:
            macro('isoRe' + key, fmt(-sp[0].real, 3))
            macro('isoIm' + key, fmt(abs(sp[0].imag), 3))
            macro('isoPeriod' + key, fmt(2 * np.pi / (abs(sp[0].imag) * RHO), 0))
            macro('isoDamp' + key, fmt(-sp[0].real / abs(sp[0]), 3))
        elif sp is not None:
            macro('isoRootSlow' + key, fmt(max(sp.real), 3))
            macro('isoRootFast' + key, fmt(min(sp.real), 3))
        macro('isoFr' + key, fmt(Fr, 3))
        macro('isoKappa' + key, fmt(kap, 2))
        macro('isoD' + key, fmt(d, 2))
    # the eta at which the roots become real in the baseline
    f = lambda eta: 4 * kd_iso(eta, th, om, sig)[1] - kd_iso(eta, th, om, sig)[0] ** 2
    lo, hi = 1e-3, 1e3
    assert f(lo) > 0 > f(hi)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    macro('isoEtaReal', fmt(lo, 2))
    numbers['iso_eta_real'] = lo


# ----------------------------------------------------------------------------------------------
# Table 3: CARA calibration across eta
# ----------------------------------------------------------------------------------------------
def table_cara():
    """Table 3: the local dynamics of the exponential calibration across the Frisch elasticity, with
    the distance to the Hopf curve. Locates the Hopf point in the Frisch elasticity, records its period
    and the speed at which the roots cross the imaginary axis, and finds the critical welfare ratio at
    three elasticities. Returns the Hopf elasticity, which Figures 1, 2, 6 and 7 need."""
    th, sig, om, ratio = KLS['theta'], KLS['sigma'], KLS['omega'], KLS['ratio']
    rows = []
    for eta in [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]:
        kap, d = kd_cara(eta, th, om, sig, ratio)
        r = roots(kap, d)
        reg = region(kap, d)
        re = np.sort(r.real)
        lab = 'exogenous' if eta == 0 else f'{eta:g}'
        rows.append((lab, kap, d, hopf_margin(kap, d), reg, re[0], abs(r[np.argmin(np.abs(r.real))].imag)))
    s = '% generated by code/scripts/run_all.py; do not edit\n'
    s += '\\begin{tblr}{lcccclc}\n\\toprule\n'
    s += ('$\\eta$ & $K/\\rho^2$ & $\\det J/\\rho^4$ & $h/\\rho^4$ & region & $\\min\\Re\\xi/\\rho$ & '
          '$|\\Im\\xi|/\\rho$ \\\\\n\\midrule\n')
    for lab, kap, d, h, reg, re0, im in rows:
        s += f'{lab} & ${kap:.2f}$ & ${d:.2f}$ & ${h:.2f}$ & {cls_name(reg)} & ${re0:.3f}$ & ${im:.3f}$ \\\\\n'
    s += '\\bottomrule\n\\end{tblr}\n'
    with open(os.path.join(TAB, 'tbl_cara.tex'), 'w') as f:
        f.write(s)
    for (lab, kap, d, h, reg, re0, im), key in zip(rows, ['Exog', 'A', 'B', 'C', 'D', 'E']):
        macro('caraKappa' + key, fmt(kap, 2)); macro('caraD' + key, fmt(d, 2)); macro('caraH' + key, fmt(h, 2))
        macro('caraRe' + key, fmt(re0, 3)); macro('caraIm' + key, fmt(im, 3))
        macro('caraPeriod' + key, fmt(2 * np.pi / (im * RHO), 0))
    # the subsistence-consumption counterpart of the calibration: the invariants depend on eps and the
    # ratio only through eps (ratio - 1), so capitalists with subsistence level cbar, for whom
    # eps = -cbar/(c* - cbar), reproduce the exponential calibration at the ratio 1 - (ratio - 1)(c* - cbar)/cbar
    macro('subsRatioHalf', fmt(1 - (ratio - 1) * 1.0, 3))        # cbar = c*/2
    macro('subsRatioTenth', fmt(1 - (ratio - 1) / 10.0, 3))      # cbar = c*/1.1
    macro('subsSigmaHalf', fmt(sig / 2, 3))                       # sigma giving sigma(c*) = sig at cbar = c*/2
    macro('subsSigmaTenth', fmt(sig / 11, 3))                     # and at cbar = c*/1.1
    etaH = hopf_in_parameter(lambda eta: kd_cara(eta, th, om, sig, ratio), 0.02, 1.0)
    kapH, dH = kd_cara(etaH, th, om, sig, ratio)
    rH = roots(kapH, dH)
    wH = abs(rH[np.argmin(np.abs(rH.real))].imag)
    macro('etaH', fmt(etaH, 3))
    macro('periodH', fmt(2 * np.pi / (wH * RHO), 0))
    macro('freqH', fmt(wH, 3))
    # the period to one decimal at the baseline discount rate and at rho = 0.10: the frequency in
    # units of rho does not depend on rho, so the period is 2 pi/(freqH rho) exactly
    macro('periodHBase', fmt(2 * np.pi / (wH * RHO), 1))
    macro('periodHTen', fmt(2 * np.pi / (wH * 0.10), 1))
    numbers['eta_H'] = etaH
    numbers['period_H'] = 2 * np.pi / (wH * RHO)
    # crossing speed d Re/d eta at the Hopf point
    de = 1e-4
    rp = roots(*kd_cara(etaH + de, th, om, sig, ratio)); rm = roots(*kd_cara(etaH - de, th, om, sig, ratio))
    rp0 = np.sort(rp.real)[0]; rm0 = np.sort(rm.real)[0]
    slope = (rp0 - rm0) / (2 * de)
    macro('crossingSlope', fmt(slope, 3))
    numbers['crossing_slope'] = slope
    # the exogenous-labour KLS ratio needed for instability (critical ratio) at eta = 0 and eta = 1
    for eta, key in [(0.0, 'Exog'), (0.25, 'A'), (1.0, 'C'), (1e12, 'Inf')]:
        rc = hopf_in_parameter(lambda r: kd_cara(eta, th, om, sig, r), 1.0, 10.0)
        st = stats_exogenous(th, om) if eta == 0 else stats_separable(th, om, eta)
        rc_closed = ratio_hopf(st, sig)              # the closed form of the proposition on the frontier
        assert abs(rc - rc_closed) < 1e-7, (eta, rc, rc_closed)
        macro('ratioH' + key, fmt(rc_closed, 3))
        numbers['ratio_H_' + key] = rc_closed
    # the two limits of the critical ratio, eta -> 0 (exogenous labour) and eta -> infinity, to two
    # decimals: the ratio cannot bear more, and the text quotes the reduction between them as a
    # rounded percentage
    macro('ratioHExogFour', fmt(ratio_hopf(stats_exogenous(th, om), sig), 2))
    macro('ratioHInfFour', fmt(ratio_hopf(stats_separable(th, om, 1e12), sig), 2))
    # the Hopf elasticity from the closed form: the eta at which the critical ratio equals the ratio
    f = lambda eta: ratio_hopf(stats_separable(th, om, eta), sig) - ratio
    lo, hi = 1e-3, 1e3
    assert f(lo) > 0 > f(hi)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    assert abs(lo - etaH) < 1e-6, (lo, etaH)
    return etaH


# ----------------------------------------------------------------------------------------------
# Table 2: subsistence capitalists across the subsistence share and eta
# ----------------------------------------------------------------------------------------------
SUB_SIGMA = 0.75      # sigma(c*) held fixed in Table 2, so that sigma_0 = SUB_SIGMA (1 - cbar/c*)
SUB_SHARES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SUB_CYCLE = dict(share=0.5, ratio=0.6)   # the row of Table 2 whose cycle is computed in full


def table_sub():
    """Table 2: the critical welfare ratio for capitalists with a subsistence level of consumption,
    u(c) = [(c - cbar)^(1 - sigma_0) - 1]/(1 - sigma_0), for whom eps = -b/(1 - b) with b = cbar/c*,
    across the subsistence share and the Frisch elasticity, at theta = 0.3, omega = 1 and
    sigma(c*) = SUB_SIGMA. The invariants depend on eps and the ratio only through eps (ratio - 1),
    so the Hopf locus is ratio = 1 + Z/eps with Z = R_H - 1 the excess of the exponential critical
    ratio of the proposition on the frontier (same stationary state) over one; eps < 0 puts the
    unstable region below the ratio. Each entry is checked against the invariants with eps and the
    ratio supplied directly: h = 0 and K > 0 there. Also records the smallest share at which the
    ratio is positive, b = Z/(1 + Z), at eta -> infinity and with exogenous labour, and checks
    that the critical ratio of the proposition falls with eta on a grid of (theta, sigma, omega)."""
    th, om, sg = KLS['theta'], KLS['omega'], SUB_SIGMA
    etas = [0.0, 0.25, 0.5, 1.0, 2.0, np.inf]
    heads = ['exogenous', '0.25', '0.5', '1', '2', '$\\infty$']

    def Z(eta):
        st = stats_exogenous(th, om) if eta == 0 else stats_separable(th, om, 1e12 if eta == np.inf else eta)
        return ratio_hopf(st, sg) - 1.0, st
    s = '% generated by code/scripts/run_all.py; do not edit\n'
    s += '\\begin{tblr}{lcccccccc}\n\\toprule\n'
    s += '& & & \\SetCell[c=6]{c} Frisch elasticity $\\eta$ & & & & & \\\\\n'
    s += '$\\bar c/c^*$ & $\\sigma_0$ & $\\varepsilon$ & ' + ' & '.join(heads) + ' \\\\\n\\midrule\n'
    rows = []
    for b in SUB_SHARES:
        eps = -b / (1.0 - b)
        s0 = sg * (1.0 - b)
        rh = []
        for eta in etas:
            z, st = Z(eta)
            r = 1.0 + z / eps
            kap, d = kappa_d(st, sg, eps=eps, ratio=r)
            assert abs(hopf_margin(kap, d)) < 1e-9 and kap > 0, (b, eta, kap, d)
            rh.append(r)
        rows.append((b, s0, eps, rh))
        s += f'{b:.1f} & ${s0:.3f}$ & ${eps:.3f}$ & ' + ' & '.join(f'${r:.3f}$' for r in rh) + ' \\\\\n'
    s += '\\bottomrule\n\\end{tblr}\n'
    with open(os.path.join(TAB, 'tbl_sub.tex'), 'w') as f:
        f.write(s)
    numbers['table_sub'] = dict(sigma_c=sg, theta=th, omega=om, etas=[str(e) for e in etas], rows=rows)
    # the smallest subsistence share admitting a government with pi > 0: |eps| > Z, i.e. b > Z/(1+Z)
    zinf, zexog = Z(np.inf)[0], Z(0.0)[0]
    assert zinf > 0 and zexog > 0
    macro('subsShareInf', fmt(zinf / (1 + zinf), 3))
    macro('subsShareExog', fmt(zexog / (1 + zexog), 3))
    numbers['subs_share'] = dict(inf=zinf / (1 + zinf), exog=zexog / (1 + zexog))
    # the proposition on the frontier: R_H strictly decreasing in eta, checked on a grid
    egrid = np.logspace(-3, 3, 61)
    for th_ in np.linspace(0.05, 0.95, 19):
        for sg_ in np.linspace(0.05, 0.95, 19):
            for om_ in np.logspace(-2, 2, 9):
                r = np.array([ratio_hopf(stats_separable(th_, om_, e), sg_) for e in egrid])
                assert np.all(np.diff(r) < 0), (th_, sg_, om_)


# ----------------------------------------------------------------------------------------------
# Figure 1: the Dockner--Feichtinger plane
# ----------------------------------------------------------------------------------------------
def fig_plane(etaH):
    """Figure 1: the path traced in the (K, det J) plane as the Frisch elasticity runs from zero to
    infinity, for the isoelastic baseline on the left and the exponential calibration on the right,
    against the two boundaries of Dockner and Feichtinger's classification. etaH marks the Hopf point
    on the right-hand panel."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True)
    etas = np.concatenate([[0.0], np.logspace(-2, 3, 400)])
    for ax, (kind, pars) in zip(axes, [('iso', BASE), ('cara', KLS)]):
        if kind == 'iso':
            pts = np.array([kd_iso(e, pars['theta'], pars['omega'], pars['sigma']) for e in etas])
        else:
            pts = np.array([kd_cara(e, pars['theta'], pars['omega'], pars['sigma'], pars['ratio']) for e in etas])
        kmin, kmax = min(pts[:, 0].min(), -1) - 1, max(pts[:, 0].max(), 1) + 1
        ylo, yhi = min(-0.5, pts[:, 1].min() - 0.5), pts[:, 1].max() * 1.15
        kk = np.linspace(kmin, kmax, 400)
        # The regions of Dockner and Feichtinger's classification are hatched, so that the words
        # placed in them name areas rather than points. Left of K = 0 and below det J = K^2/4: four
        # real roots, two of them negative. Right of K = 0 and below the Hopf curve
        # det J = K^2/4 + K/2: four roots with positive real parts. Unhatched, above det J = K^2/4:
        # two complex pairs, one of them with negative real parts. The two hatchings run in opposite
        # directions, so that direction and not tone separates them, which a photocopier preserves;
        # hatch.linewidth is set here and not in the shared style, since no other figure hatches.
        plt.rcParams['hatch.linewidth'] = 0.5
        xs = np.linspace(kmin, kmax, 600)
        neg, pos = xs < 0, xs > 0
        ax.fill_between(xs[neg], 0, np.minimum(xs[neg] ** 2 / 4, yhi), facecolor='none',
                        edgecolor=HATCH_EDGE, hatch='///', lw=0.0, zorder=0)
        ax.fill_between(xs[pos], 0, np.minimum(xs[pos] ** 2 / 4 + xs[pos] / 2, yhi), facecolor='none',
                        edgecolor=HATCH_EDGE, hatch='\\\\\\', lw=0.0, zorder=0)
        ax.plot(kk, kk ** 2 / 4, color=INK2, lw=0.9, ls='--')
        kp = kk[kk > 0]
        ax.plot(kp, kp ** 2 / 4 + kp / 2, color=DO, lw=1.2)
        ax.plot(pts[:, 0], pts[:, 1], color=BLUE, lw=1.6)
        ax.plot(pts[0, 0], pts[0, 1], 'o', color=BLUE, ms=4)
        # the fractional sizes here are squeezed to fit this figure; style.ANNOT is the default
        if kind == 'cara':
            # placed in the free space below the locus, with a leader, so that it crosses neither the
            # vertical axis at K = 0 nor the two boundary curves
            ax.annotate('$\\eta=0$', (pts[0, 0], pts[0, 1]), xytext=(6.0, 1.0), textcoords='data', fontsize=7.5, bbox=LB, color=style.INK, ha='left', va='center', arrowprops=style.LEADER)
        else:
            # centred over the end of the locus, where nothing else lies, so that it cannot be read
            # as a label for the dashed boundary passing below it
            ax.annotate('$\\eta=0$', (pts[0, 0], pts[0, 1]), xytext=(0, 9), textcoords='offset points', fontsize=7.5, bbox=LB, color=style.INK, ha='center')
        # on the left the locus runs up to the vertical axis, so the labels go above and to the
        # left of their markers to keep the one at eta = 0.25 clear of it
        off = (-10, 7) if kind == 'iso' else (4, 3)
        for e in [0.25, 1.0, 4.0]:
            i = np.argmin(np.abs(etas - e))
            ax.plot(pts[i, 0], pts[i, 1], 'o', color=BLUE, ms=3)
            ax.annotate(f'$\\eta={e:g}$', (pts[i, 0], pts[i, 1]), xytext=off, textcoords='offset points', fontsize=7.5, bbox=LB, color=style.INK)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_xlabel('$K/\\rho^2$')
        ax.set_ylabel('$\\det J/\\rho^4$')
        if kind == 'iso':
            ax.set_title('Isoelastic capitalists')
            ax.text(0.03, 0.93, 'saddle,\nreal roots', transform=ax.transAxes, fontsize=7.5, color=INK, va='top', bbox=LB)
            ax.text(0.40, 0.93, 'saddle,\ncomplex roots', transform=ax.transAxes, fontsize=7.5, color=INK, va='top', bbox=LB)
        else:
            ax.set_title('Exponential capitalists (Kemp\u2013Long\u2013Shimomura)')
            ax.text(0.70, 0.35, 'completely\nunstable', transform=ax.transAxes, fontsize=7.5, color=style.INK, bbox=LB)
            # in the wedge above the Hopf curve, clear of the vertical axis at K = 0
            ax.text(0.4, yhi * 0.97, 'saddle,\ncomplex\nroots', fontsize=7.5, color=INK, va='top', ha='left', bbox=LB)
            i = np.argmin(np.abs(etas - etaH))
            ax.plot(pts[i, 0], pts[i, 1], 's', color=DO, ms=5, mfc='white', mew=1.2)
            ax.annotate(f'Hopf, $\\eta={etaH:.2f}$', (pts[i, 0], pts[i, 1]), xytext=(0.3, 8.0), textcoords='data', fontsize=7.5, bbox=LB, color=style.INK, ha='left', va='center', arrowprops=style.LEADER)
        ax.set_xlim(kmin, kmax)
        ax.set_ylim(ylo, yhi)
    style.save(fig, 'fig_plane', FIG)


# ----------------------------------------------------------------------------------------------
# Figure 3: real versus complex roots in the (sigma, omega) plane, isoelastic, example (i)
# ----------------------------------------------------------------------------------------------
def fig_map():
    """Figure 3: the curve separating real from complex roots in the plane of the two elasticities of
    marginal utility, at two capital shares and four labour-supply responses. Also records the largest
    capitalists' elasticity still giving complex roots at the top of the range."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, constrained_layout=True)
    sig = np.linspace(0.02, 0.98, 241)
    om = np.linspace(1.0, 8.0, 241)
    S, O = np.meshgrid(sig, om)
    for ax, th in zip(axes, [BASE['theta'], ALT_THETA]):
        # one hue for the one family (the Frisch elasticity), told apart by line style; the
        # exogenous-labour boundary is black and dashed
        for eta, col, ls, lab in [(0.0, INK, '--', 'exogenous'), (0.5, BLUE, '-', '$\\eta=0.5$'), (2.0, BLUE, (0, (5, 2)), '$\\eta=2$'), (1e12, BLUE, '-.', '$\\eta\\to\\infty$')]:
            st = stats_exogenous(th, O) if eta == 0 else stats_separable(th, O, eta)
            kap, d = kappa_d(st, S)
            F = 4 * d - kap ** 2
            cs = ax.contour(S, O, F, levels=[0.0], colors=[col], linewidths=[1.1 if eta == 0 else 1.4], linestyles=[ls])
            # label on the curve at omega = 6.5, to its right
            try:
                seg = max(cs.allsegs[0], key=len)
                j = np.argmin(np.abs(seg[:, 1] - 6.5))
                ax.annotate(lab, (seg[j, 0], seg[j, 1]), xytext=(4, 0), textcoords='offset points', fontsize=7.5, color=style.INK, ha='left', va='center', bbox=LB)
            except (IndexError, ValueError):
                pass
        ax.set_xlabel('$\\sigma$ (capitalists)')
        ax.set_title(f'$\\theta={th}$')
        ax.text(0.03, 0.95, 'complex roots\n(spiral)', transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color=INK, bbox=LB)
        ax.text(0.97, 0.05, 'real roots\n(monotone)', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5, color=INK, bbox=LB)
    axes[0].set_ylabel('$\\omega$ (workers)')
    style.save(fig, 'fig_map', FIG)
    # the largest sigma with complex roots at omega = 8, theta = 0.3, eta -> infinity
    f = lambda sg: 4 * kappa_d(stats_separable(0.3, 8.0, 1e12), sg)[1] - kappa_d(stats_separable(0.3, 8.0, 1e12), sg)[0] ** 2
    lo, hi = 0.01, 0.9
    assert f(lo) > 0 > f(hi)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    macro('mapSigmaInf', fmt(lo, 2))


# ----------------------------------------------------------------------------------------------
# Figure 4: frontiers against eta
# ----------------------------------------------------------------------------------------------
_INTERVAL_CHECKED = {}


def theta_min(eta, om_max):
    """The smallest capital share at which some admissible pair of elasticities is completely unstable,
    at Frisch elasticity eta, searching over the workers' elasticity up to om_max. Bisection on the
    capital share, with a grid search at each trial. Returns nan when even a share of one is stable."""
    sigs = np.linspace(0.01, 0.99, 99)
    oms = 10 ** np.linspace(-1, np.log10(om_max), 120)
    S_, O_ = np.meshgrid(sigs, oms, indexing='ij')

    def unstable(th):
        st = stats_separable(th, O_, eta)
        kap, d = kappa_d(st, S_)
        return np.any((d > kap ** 2 / 4) & (hopf_margin(kap, d) < 0))

    lo, hi = 0.5, 0.9999
    if not unstable(hi):
        return np.nan
    # The bisection needs the unstable set to be upward closed in the capital share: otherwise the
    # crossing it brackets need not be the smallest one. Appendix C states that this is checked on
    # the grid and not proved, and this is the check. Scanning the whole grid at every call would
    # multiply the run time, so the check runs once per (eta, om_max) and is cached.
    key = (float(eta), float(om_max))
    if key not in _INTERVAL_CHECKED:
        flags = [unstable(t) for t in np.linspace(0.5, 0.9999, 60)]
        first = flags.index(True)
        assert all(flags[first:]), (
            'the completely unstable set is not an interval in theta at eta = %g, om_max = %g: %s'
            % (eta, om_max, ''.join('u' if f else '.' for f in flags)))
        _INTERVAL_CHECKED[key] = True
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if unstable(mid):
            hi = mid
        else:
            lo = mid
    return hi


def fig_frontier():
    """Figure 4: on the left, the smallest capital share compatible with instability, against the
    Frisch elasticity, for three ceilings on the workers' elasticity; on the right, the critical
    welfare ratio for the exponential case at two capital shares, against the dotted Kemp, Long and
    Shimomura value."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    ax = axes[0]
    etas = np.logspace(-1, 2, 25)
    res = {}
    for om_max, ls in [(5, '-.'), (10, (0, (5, 2))), (100, '-')]:      # one hue, one family, three styles
        tm = np.array([theta_min(e, om_max) for e in etas])
        res[om_max] = tm
        ax.plot(etas, tm, color=BLUE, lw=1.6, ls=ls)
        j = np.where(np.isfinite(tm))[0][-1]
        ax.annotate(f'$\\omega\\leq{om_max}$', (etas[j], tm[j]), xytext=(-4, 5), textcoords='offset points', fontsize=7.5, color=style.INK, ha='right', bbox=LB)
    ax.set_xscale('log')
    ax.set_xlabel('Frisch elasticity $\\eta$')
    ax.set_ylabel('smallest capital share $\\theta$ with instability')
    ax.set_title('Isoelastic capitalists')
    ax.set_ylim(0.85, 1.0)
    numbers['theta_min'] = {str(k): list(zip(etas.tolist(), v.tolist())) for k, v in res.items()}
    macro('thetaMinInfTen', fmt(theta_min(1e9, 10), 3))
    macro('thetaMinInfHundred', fmt(theta_min(1e9, 100), 3))
    macro('thetaMinOneTen', fmt(theta_min(1.0, 10), 3))
    macro('thetaMinOneHundred', fmt(theta_min(1.0, 100), 3))
    macro('thetaMinHalfTen', fmt(theta_min(0.5, 10), 3))
    # right: critical ratio pi u'/m for the CARA case
    ax = axes[1]
    etas2 = np.concatenate([[0.0], np.logspace(-2, 1.3, 60)])
    for th, ls in [(BASE['theta'], '-'), (ALT_THETA, (0, (5, 2)))]:      # one hue, two capital shares, two styles
        rc = []
        for e in etas2:
            try:
                rc.append(hopf_in_parameter(lambda r: kd_cara(e, th, KLS['omega'], KLS['sigma'], r), 1.0001, 20.0))
            except AssertionError:
                rc.append(np.nan)
        rc = np.array(rc)
        ax.plot(etas2[1:], rc[1:], color=BLUE, lw=1.6, ls=ls)
        ax.plot([0.01], [rc[0]], 'o', color=BLUE, ms=4)
        ax.annotate(f'$\\theta={th}$', (etas2[-1], rc[-1]), xytext=(-4, 5), textcoords='offset points', fontsize=7.5, color=style.INK, ha='right', bbox=LB)
        numbers[f'ratio_H_theta{th}'] = list(zip(etas2.tolist(), rc.tolist()))
    ax.axhline(KLS['ratio'], color=INK2, lw=0.9, ls='--')
    # both labels sit above every curve: the reference line is named at its right end, where the
    # two frontiers are far below it, and the region label goes in the top right corner
    ax.set_ylim(1.55, 2.05)
    ax.annotate('Kemp\u2013Long\u2013Shimomura ratio', (etas2[-1], KLS['ratio']), xytext=(0, 3), textcoords='offset points', fontsize=7.5, color=style.INK, ha='right', va='bottom', bbox=LB)
    ax.set_xscale('log')
    ax.set_xlabel('Frisch elasticity $\\eta$ (dot: exogenous labor)')
    ax.set_ylabel("critical $\\pi u'(c^*)/m^*$")
    ax.set_title('Exponential capitalists')
    ax.text(0.97, 0.93, 'unstable above the curve', transform=ax.transAxes, ha='right', va='top', fontsize=7.5, color=INK, bbox=LB)
    style.save(fig, 'fig_frontier', FIG)


# ----------------------------------------------------------------------------------------------
# Figure 5: saddle paths (nonlinear) from k0 = 0.9 k*, isoelastic baseline, at PATH_RATIO
# ----------------------------------------------------------------------------------------------
def fig_paths():
    """Figure 5: the optimal tax, capital, labour and workers' consumption along the nonlinear saddle
    path from a capital stock a tenth below its target, with labour exogenous and at two Frisch
    elasticities. The welfare ratio is PATH_RATIO, below one, so that the planner starts by taxing
    capital. Records the initial and lowest tax rate, the date the tax turns negative, and how far the
    linearised path strays from the nonlinear one."""
    th, sig, om = BASE['theta'], BASE['sigma'], BASE['omega']
    T, t = 150.0, np.linspace(0, 150.0, 601)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), constrained_layout=True)
    res = {}
    # one hue for the one family (the Frisch elasticity), told apart by line style; exogenous labour black
    for eta, col, ls, lw, lab, exog in [(1.0, INK, '-', 1.0, 'exogenous labor', True), (0.5, BLUE, '-', 1.5, '$\\eta=0.5$', False), (2.0, BLUE, (0, (5, 2)), 1.5, '$\\eta=2$', False)]:
        e = make_economy(RHO, th, sig, 1.0, 'separable', omega=om, eta=eta, exog=exog, ratio=PATH_RATIO)
        ss = e.steady_state()
        k0 = 0.9 * ss['k']
        sol = nonlinear_path(e, k0, 300.0, n=300, tol=1e-8)
        assert sol.status == 0, sol.message
        X = sol.sol(t).T
        Xl = linear_path(e, k0, t)
        det = path_details(e, X)
        key = 'exog' if exog else f'eta{eta:g}'
        res[key] = dict(tau=det['tau'].tolist(), k=(X[:, 0] / ss['k']).tolist(), l=(det['l'] / ss['l']).tolist(),
                        cL=(det['cL'] / ss['cL']).tolist(), t=t.tolist(), tau0=float(det['tau'][0]),
                        tau_min=float(det['tau'].min()), t_sign=float(t[np.argmax(det['tau'] < 0)]) if np.any(det['tau'] < 0) else None,
                        lin_dev=np.max(np.abs(X[:, :3] - Xl[:, :3]) / np.abs(ss['x'][:3]), axis=0).tolist(),
                        pi=e.pi)
        axes[0, 0].plot(t, 100 * det['tau'], color=col, lw=lw, ls=ls)
        axes[0, 1].plot(t, X[:, 0] / ss['k'], color=col, lw=lw, ls=ls)
        axes[1, 0].plot(t, det['l'] / ss['l'], color=col, lw=lw, ls=ls)
        axes[1, 1].plot(t, det['cL'] / ss['cL'], color=col, lw=lw, ls=ls)
        # the exogenous label goes to the right of t = 50, above the curves, where the three paths
        # have separated from one another; the other two sit to the right of their own curve
        j, off, ha = (280, (0, 9), 'center') if exog else ((50, (8, 2), 'left') if eta == 0.5 else (12, (8, 2), 'left'))
        axes[0, 0].annotate(lab, (t[j], 100 * det['tau'][j]), xytext=off, textcoords='offset points', fontsize=7.5, color=style.INK, ha=ha, bbox=LB)
        j2, off = (400, (0, 7)) if exog else ((12, (10, -10)) if eta == 0.5 else (3, (12, 0)))
        axes[1, 0].annotate(lab, (t[j2], det['l'][j2] / ss['l']), xytext=off, textcoords='offset points', fontsize=7.5, color=style.INK, bbox=LB)
        macro('pathTauZero' + ('Exog' if exog else ('B' if eta == 0.5 else 'D')), fmt(100 * det['tau'][0], 1))
        macro('pathTauMin' + ('Exog' if exog else ('B' if eta == 0.5 else 'D')), fmt(100 * det['tau'].min(), 2))
        macro('pathLinDev' + ('Exog' if exog else ('B' if eta == 0.5 else 'D')), fmt(100 * max(res[key]['lin_dev']), 2))
        if res[key]['t_sign'] is not None:
            macro('pathTSign' + ('Exog' if exog else ('B' if eta == 0.5 else 'D')), fmt(res[key]['t_sign'], 0))
    axes[0, 0].axhline(0, color=INK2, lw=0.6)
    axes[0, 0].set_ylabel('tax rate $\\tau$ (per cent)')
    axes[0, 1].set_ylabel('capital $k/k^*$')
    axes[1, 0].set_ylabel('labor $l/l^*$')
    axes[1, 1].set_ylabel("workers' consumption $c_L/c_L^*$")
    for ax in axes.ravel():
        ax.set_xlabel('years')
    style.save(fig, 'fig_paths', FIG)
    numbers['paths'] = res
    macro('pathPi', fmt(res['exog']['pi'], 3))


# ----------------------------------------------------------------------------------------------
# Figure 6: periodic orbits near the Hopf point, CARA calibration
# ----------------------------------------------------------------------------------------------
def fig_cycle(etaH):
    """Figure 6: a branch of periodic orbits of the exponential calibration, continued in amplitude,
    with the Frisch elasticity as the second unknown so that each orbit is exact rather than a local
    approximation. Each orbit is verified by integrating the vector field over one period from a point
    on it; the largest closure error over the branch is recorded as a macro. The right-hand panel shows
    that the squared amplitude is linear in the distance from the Hopf elasticity, as a subcritical
    Hopf bifurcation requires."""
    th, sig, om, ratio = KLS['theta'], KLS['sigma'], KLS['omega'], KLS['ratio']
    e = make_economy(RHO, th, sig, 1.0, 'separable', omega=om, eta=etaH, ratio=ratio, cara=True)
    ss = e.steady_state()
    amps = [0.01, 0.02, 0.04, 0.06, 0.08, 0.09, 0.10, 0.11, 0.12]
    branch = []
    orbits = {}
    closure = []
    guess = None
    for a in amps:
        sol = periodic_orbit_branch(e, a * ss['k'], param='eta', n=160, tol=1e-7, guess=guess)
        assert sol.status == 0, (a, sol.message)
        s = np.linspace(0, 1, 401)
        Y = sol.sol(s)
        # evaluate the tax along the orbit at the orbit's eta
        e.V.eta = sol.p[1]; e.V.normalise(ss['w'], ss['cL'], ss['l'])
        det = path_details(e, Y.T)
        # the orbit is a solution of the nonlinear system and not of its discretisation: integrating
        # the vector field from a point of the collocation orbit over one period must return to it
        y0 = sol.sol(0.0)
        iv = solve_ivp(lambda t, x: e.G(x), (0.0, sol.p[0]), y0, rtol=1e-10, atol=1e-13, dense_output=True)
        assert iv.success, (a, iv.message)
        sc = np.abs(ss['x'])[:, None]
        sv = np.linspace(0, 1, 101)
        closure.append(float(np.max(np.abs(iv.sol(sv * sol.p[0]) - sol.sol(sv)) / sc)))
        e.V.eta = etaH; e.V.normalise(ss['w'], ss['cL'], ss['l'])
        branch.append((a, sol.p[0], sol.p[1], float(det['tau'].max()), float(det['tau'].min())))
        orbits[a] = dict(s=s.tolist(), k=(Y[0] / ss['k']).tolist(), tau=det['tau'].tolist(),
                         l=(det['l'] / ss['l']).tolist(), T=sol.p[0], eta=sol.p[1])
        guess = (sol.sol(np.linspace(0, 1, 160)), list(sol.p))
    numbers['branch'] = branch
    numbers['orbits'] = {str(a): v for a, v in orbits.items()}
    numbers['orbit_closure'] = closure
    macro('orbClosure', fmt_pow(max(closure)))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    ax = axes[0]
    for a, lw in zip([0.02, 0.04, 0.08], [0.8, 1.3, 1.8]):          # one hue, one family, three weights
        o = orbits[a]
        ax.plot(o['k'], 100 * np.array(o['tau']), color=BLUE, lw=lw)
        j = np.argmax(o['k'])
        ax.annotate(f'{100 * a:.0f}%', (o['k'][j], 100 * o['tau'][j]), xytext=(3, 0), textcoords='offset points', fontsize=7.5, color=style.INK, bbox=LB)
    ax.plot(1, 0, 'o', color=INK2, ms=3)
    ax.set_xlabel('capital $k/k^*$')
    ax.set_ylabel('tax rate $\\tau$ (per cent)')
    ax.set_title('Orbits in the $(k,\\tau)$ plane')
    ax = axes[1]
    o = orbits[0.08]
    tt = np.array(o['s']) * o['T']
    ax.plot(tt, 100 * np.array(o['tau']), color=BLUE, lw=1.8)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel('years')
    ax.set_ylabel('tax rate $\\tau$ (per cent)')
    ax.set_title('One period, amplitude 8%')
    ax = axes[2]
    br = np.array([b for b in branch if b[0] <= 0.08])
    ax.plot(etaH - br[:, 2], br[:, 0] ** 2, 'o-', color=BLUE, ms=3, lw=1.2)
    ax.set_xlabel('$\\eta_H-\\eta$')
    ax.set_ylabel('squared amplitude $(\\Delta k/k^*)^2$')
    ax.set_title('Branch of periodic orbits')
    style.save(fig, 'fig_cycle', FIG)
    for a, T, eta, tmax, tmin in branch:
        key = {0.01: 'One', 0.02: 'Two', 0.04: 'Four', 0.06: 'Six', 0.08: 'Eight',
               0.09: 'Nine', 0.10: 'Ten', 0.11: 'Eleven', 0.12: 'Twelve'}[a]
        macro('orbEta' + key, fmt(eta, 4))
        macro('orbT' + key, fmt(T, 1))
        macro('orbTauMax' + key, fmt(100 * tmax, 1))
        macro('orbTauMin' + key, fmt(100 * tmin, 1))
        macro('orbSubsidy' + key, fmt(-100 * tmin, 1))      # the subsidy as a positive number
    # linearity of a^2 in eta_H - eta: the slope of the squared amplitude against eta_H - eta, as the
    # right-hand panel plots it, at the two smallest amplitudes
    sl = [b[0] ** 2 / (etaH - b[2]) for b in branch]
    macro('orbSlopeOne', fmt(sl[0], 2))
    macro('orbSlopeTwo', fmt(sl[1], 2))
    # the normal form gives linearity only to leading order: the secant slope falls along the branch
    macro('orbSlopeLast', fmt(sl[-1], 2))
    macro('orbSlopeDrop', fmt(100 * (sl[0] - sl[-1]) / sl[0], 0))
    return orbits


# ----------------------------------------------------------------------------------------------
# NOT IN THE PAPER: the three regimes in the (capital, tax) plane
# ----------------------------------------------------------------------------------------------
def _arrow_along(ax, x, y, j, col):
    """A motion arrowhead on the curve (x, y) at index j, pointing forward along it."""
    ax.annotate('', xy=(x[j + 1], y[j + 1]), xytext=(x[j], y[j]), arrowprops=dict(color=col, **style.MOTION))


def tau_linear(e, X):
    """The tax rate along a linearised path, to first order: tau = 1 - rbar/f_1 with both the net
    return and the gross return linearised about the stationary state, where tau = 0."""
    st = e.statistics()
    ss = e.steady_state()
    dx = X - ss['x']
    drb = dx @ st['rbar_grad']
    return (st['Fk'] * dx[:, 0] + (st['Fr'] - 1.0) * drb) / e.rho


def lyap_hopf(etaH, h=2e-3):
    """First Lyapunov coefficient at the Hopf point of the exponential calibration, by formula (5.62) of
    Kuznetsov (Elements of Applied Bifurcation Theory), with the second and third derivatives of the vector
    field taken by central differences. Coordinates are deviations relative to (k*, c*, m*, m*/rho) and
    time is in units of 1/rho, so that the coefficient is comparable across economies. A positive value
    means a subcritical bifurcation: the orbits coexist with a saddle."""
    th, sig, om, ratio = KLS['theta'], KLS['sigma'], KLS['omega'], KLS['ratio']
    e = make_economy(RHO, th, sig, 1.0, 'separable', omega=om, eta=etaH, ratio=ratio, cara=True)
    ss = e.steady_state()
    xs = ss['x']
    Dg = np.array([ss['k'], ss['c'], ss['m'], ss['m'] / RHO])

    def F(y):
        return e.G(xs + Dg * y) / Dg / RHO
    A = np.zeros((4, 4))
    for j in range(4):
        u = np.zeros(4); u[j] = 1e-6
        A[:, j] = (F(u) - F(-u)) / 2e-6

    def d2(u):
        return (F(h * u) - 2 * F(0 * u) + F(-h * u)) / h ** 2

    def d3(u):
        return (F(2 * h * u) - 2 * F(h * u) + 2 * F(-h * u) - F(-2 * h * u)) / (2 * h ** 3)

    def B(u, v):
        return 0.25 * (d2(u + v) - d2(u - v))

    def C(u, v, w):
        return sum(a * b * d3(u + a * v + b * w) for a in (1, -1) for b in (1, -1)) / 24.0

    def Bc(u, v):
        return (B(u.real, v.real) - B(u.imag, v.imag)) + 1j * (B(u.real, v.imag) + B(u.imag, v.real))

    def Cc(u, v, w):
        out = 0
        for pu, cu in ((u.real, 1), (u.imag, 1j)):
            for pv, cv in ((v.real, 1), (v.imag, 1j)):
                for pw, cw in ((w.real, 1), (w.imag, 1j)):
                    out = out + cu * cv * cw * C(pu, pv, pw)
        return out
    w, V = np.linalg.eig(A)
    i = min([j for j in range(4) if w[j].imag > 1e-9], key=lambda j: abs(w[j].real))
    wH = w[i].imag
    q = V[:, i] / np.linalg.norm(V[:, i])
    wl, U = np.linalg.eig(A.T)
    p = U[:, int(np.argmin(np.abs(wl - np.conj(w[i]))))]
    p = p / np.conj(np.vdot(p, q))
    qb = np.conj(q)
    t = (np.vdot(p, Cc(q, q, qb)) - 2 * np.vdot(p, Bc(q, np.linalg.solve(A, Bc(q, qb))))
         + np.vdot(p, Bc(qb, np.linalg.solve(2j * wH * np.eye(4) - A, Bc(q, q)))))
    l1 = float(np.real(t) / (2 * wH))
    numbers['lyap_compliant'] = dict(l1=l1, re_at_hopf=float(w[i].real), freq=float(wH), step=h)
    macro('lyapCompliant', fmt(l1, 2))
    return l1


def fig_regimes(etaH, orbits):
    """NOT IN THE PAPER. The optimal path in the plane of capital and the tax rate in each of the three regimes
    of the Dockner--Feichtinger classification that the paper meets. Left: real stable roots (isoelastic
    baseline, eta = 4), monotone convergence from a tenth below and a tenth above the stationary capital
    stock. Middle: complex stable roots (isoelastic baseline, exogenous labour), the damped spiral from
    the same two starting points. Both solve the nonlinear canonical system. Right: the exponential
    calibration at the Frisch elasticity of the orbit of eight per cent amplitude, below the Hopf point,
    where the periodic orbit coexists with the convergent spiral: the dashed curve is a trajectory of
    the linearised system on its stable eigenspace, starting three per cent below the stationary
    capital stock, which winds in towards the stationary state while the orbit around it closes."""
    th, sig, om = BASE['theta'], BASE['sigma'], BASE['omega']
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), constrained_layout=True)
    t = np.linspace(0, 300.0, 1201)
    panels = [(axes[0], 4.0, False, 'Real roots: monotone ($\\eta=4$)'),
              (axes[1], 1.0, True, 'Complex roots: spiral (exogenous labor)')]
    for ax, eta, exog, title in panels:
        e = make_economy(RHO, th, sig, 1.0, 'separable', omega=om, eta=eta, exog=exog, ratio=PATH_RATIO)
        ss = e.steady_state()
        for frac, col in [(0.9, BLUE), (1.1, DO)]:
            k0 = frac * ss['k']
            sol = nonlinear_path(e, k0, 300.0, n=300, tol=1e-8)
            assert sol.status == 0, sol.message
            X = sol.sol(t).T
            tau = 100 * path_details(e, X)['tau']
            ax.plot(X[:, 0] / ss['k'], tau, color=col, lw=1.5)
            for j in (8, 60, 200):
                _arrow_along(ax, X[:, 0] / ss['k'], tau, j, col)
            ax.annotate(f'$k_0={frac:g}k^*$', (X[0, 0] / ss['k'], tau[0]), xytext=(6, -2) if frac < 1 else (-6, -2),
                        textcoords='offset points', fontsize=7.5, color=style.INK, ha='left' if frac < 1 else 'right',
                        va='top', bbox=LB)
        # the phase portrait on the stable eigenspace of the linearised system: trajectories from a
        # ring of starting points, drawn thin, so that the node (real roots) and the focus (complex
        # roots) show, with the two optimal paths above as the trajectories that satisfy mu(0) = 0
        vals, vecs = eigen(e.jacobian())
        tl = np.linspace(0, 250.0, 1001)
        for ph in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            if abs(vals[0].imag) > 1e-9:
                i0 = 0 if vals[0].imag > 0 else 1
                v = vecs[:, i0] / vecs[0, i0]
                dev = np.real(0.08 * ss['k'] * np.exp(1j * ph) * np.outer(np.exp(vals[i0] * tl), v))
            else:
                v1, v2 = vecs[:, 0].real / vecs[0, 0].real, vecs[:, 1].real / vecs[0, 1].real
                dev = 0.08 * ss['k'] * (np.cos(ph) * np.outer(np.exp(vals[0].real * tl), v1)
                                        + np.sin(ph) * np.outer(np.exp(vals[1].real * tl), v2))
            Xl = ss['x'] + dev
            taul = 100 * tau_linear(e, Xl)
            ax.plot(Xl[:, 0] / ss['k'], taul, color=AQUA, lw=0.6, alpha=0.8)
            _arrow_along(ax, Xl[:, 0] / ss['k'], taul, 20, AQUA)
        ax.plot(1, 0, 'o', color=INK2, ms=3)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(0.86, 1.14)
    # right: the cycle and the spiral inside it, exponential calibration at the eta of the 8% orbit
    ax = axes[2]
    o = orbits[0.08]
    kk, tt = np.array(o['k']), 100 * np.array(o['tau'])
    ax.plot(kk, tt, color=DO, lw=1.5)
    for j in (40, 240):
        _arrow_along(ax, kk, tt, j, DO)
    ax.annotate('periodic orbit', (kk[np.argmax(kk)], tt[np.argmax(kk)]), xytext=(-2, 8), textcoords='offset points',
                fontsize=7.5, color=style.INK, ha='right', bbox=LB)
    e = make_economy(RHO, KLS['theta'], KLS['sigma'], 1.0, 'separable', omega=KLS['omega'], eta=o['eta'],
                     ratio=KLS['ratio'], cara=True)
    ss = e.steady_state()
    vals, vecs = eigen(e.jacobian())
    i0 = 0 if vals[0].imag > 0 else 1                      # the stable root with positive frequency
    v = vecs[:, i0] / vecs[0, i0]                          # k-component real: kdot = 0 at the start
    t2 = np.linspace(0, 650.0, 2601)
    Xl = ss['x'] + np.real(-0.03 * ss['k'] * np.outer(np.exp(vals[i0] * t2), v))
    taul = 100 * tau_linear(e, Xl)
    ax.plot(Xl[:, 0] / ss['k'], taul, color=BLUE, lw=0.9, ls='--')
    _arrow_along(ax, Xl[:, 0] / ss['k'], taul, 60, BLUE)
    ax.annotate('convergent spiral\n(linearised)', (Xl[0, 0] / ss['k'], taul[0]), xytext=(-4, -4), textcoords='offset points',
                fontsize=7.5, color=style.INK, ha='right', va='top', bbox=LB)
    ax.plot(1, 0, 'o', color=INK2, ms=3)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_title(f'Limit cycle ($\\eta={o["eta"]:.3f}<\\eta_H$)', fontsize=8.5)
    for ax in axes:
        ax.set_xlabel('capital $k/k^*$')
    axes[0].set_ylabel('tax rate $\\tau$ (per cent)')
    style.save(fig, 'fig_regimes', FIG)


# ----------------------------------------------------------------------------------------------
# NOT IN THE PAPER: the welfare ratio against the Frisch elasticity, by Dockner--Feichtinger region
# ----------------------------------------------------------------------------------------------
def fig_tradeoff(etaH):
    """NOT IN THE PAPER. The exponential calibration in the plane of the Frisch elasticity and the welfare
    ratio pi u'(c*)/m* (left) and in the plane of the Frisch elasticity and the capitalists' elasticity
    of marginal utility (right), with Dockner and Feichtinger's regions shaded: saddle with real roots,
    saddle with complex roots, completely unstable. The Hopf curve is the closed form of the
    proposition on the frontier. The horizontal line on the left is the Kemp--Long--Shimomura ratio,
    and the square the Hopf point of Table 3."""
    th, sig, om, ratio = KLS['theta'], KLS['sigma'], KLS['omega'], KLS['ratio']
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    etas = np.logspace(-2, 2, 241)
    fills = {'i': '#dfe9f6', 'ii': '#d8f3e8', 'iv': '#f6e3cf'}   # light tints of the three slots, text stays black

    def code(kap, d):
        return 0 if (kap < 0 and d <= kap ** 2 / 4) else (1 if hopf_margin(kap, d) > 0 and d > kap ** 2 / 4 else 2)

    def draw(ax, X, Y, Z, xlabel, ylabel):
        ax.contourf(X, Y, Z, levels=[-0.5, 0.5, 1.5, 2.5], colors=[fills['i'], fills['ii'], fills['iv']])
        ax.contour(X, Y, Z, levels=[0.5], colors=[INK2], linewidths=[0.9], linestyles=['--'])
        ax.contour(X, Y, Z, levels=[1.5], colors=[DO], linewidths=[1.4])
        ax.set_xscale('log')
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    # left: (eta, ratio)
    ratios = np.linspace(1.0, 3.0, 201)
    E, R = np.meshgrid(etas, ratios)
    Z = np.zeros_like(E)
    for i in range(E.shape[0]):
        for j in range(E.shape[1]):
            Z[i, j] = code(*kd_cara(E[i, j], th, om, sig, R[i, j]))
    ax = axes[0]
    draw(ax, E, R, Z, 'Frisch elasticity $\\eta$', "welfare ratio $\\pi u'(c^*)/m^*$")
    ax.axhline(ratio, color=INK2, lw=0.8, ls='-.')   # no dotted lines in these papers
    ax.plot([etaH], [ratio], 's', color=DO, ms=5, mfc='white', mew=1.2)
    ax.annotate(f'Hopf point, $\\eta_H={etaH:.2f}$', (etaH, ratio), xytext=(8, 6), textcoords='offset points', fontsize=7.5, color=style.INK, bbox=LB)
    ax.text(0.03, 0.95, 'completely unstable', transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color=INK, bbox=LB)
    ax.text(0.97, 0.04, 'saddle, real roots', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5, color=INK, bbox=LB)
    ax.text(0.97, 0.19, 'saddle, complex roots', transform=ax.transAxes, ha='right', va='bottom', fontsize=7.5, color=INK, bbox=LB)
    ax.annotate('Hopf curve $R_H(\\eta)$', (3.0, ratio_hopf(stats_separable(th, om, 3.0), sig)), xytext=(0, 5), textcoords='offset points', ha='center', va='bottom', fontsize=7.5, color=INK, bbox=LB)
    ax.set_title(f'$\\sigma(c^*)={sig}$')
    # right: (eta, sigma) at the Kemp--Long--Shimomura ratio
    sigs = np.linspace(0.05, 0.95, 181)
    E2, S2 = np.meshgrid(etas, sigs)
    Z2 = np.zeros_like(E2)
    for i in range(E2.shape[0]):
        for j in range(E2.shape[1]):
            Z2[i, j] = code(*kd_cara(E2[i, j], th, om, S2[i, j], ratio))
    ax = axes[1]
    draw(ax, E2, S2, Z2, 'Frisch elasticity $\\eta$', '$\\sigma(c^*)$ (capitalists)')
    ax.axhline(sig, color=INK2, lw=0.8, ls='-.')
    ax.plot([etaH], [sig], 's', color=DO, ms=5, mfc='white', mew=1.2)
    ax.text(0.03, 0.95, 'completely unstable', transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color=INK, bbox=LB)
    ax.text(0.5, 0.04, 'saddle, complex roots', transform=ax.transAxes, ha='center', va='bottom', fontsize=7.5, color=INK, bbox=LB)
    ax.set_title(f"$\\pi u'(c^*)/m^*={ratio}$")
    style.save(fig, 'fig_tradeoff', FIG)
    numbers['tradeoff_ratio_grid'] = dict(etas=etas.tolist(), ratios=ratios.tolist())


# ----------------------------------------------------------------------------------------------
# Figure 2: the pass-through against the pass-through the frontier requires
# ----------------------------------------------------------------------------------------------
def fig_cross(etaH):
    """The frontier in the one statistic that carries the labour margin. F_r is the response of the
    gross return to the net return, which endogenous labour raises from zero; F_r^H is the value at
    which h = 0, computed from the remaining statistics at the same Frisch elasticity. The economy
    is completely unstable where the first exceeds the second. Left: the exponential calibration, in
    which the two cross at eta_H. Right: the isoelastic baseline, in which F_r is bounded above by
    the capital share and F_r^H below by 1/(2-sigma), so the curves cannot meet at any elasticity."""
    etas = np.logspace(-1.3, 1.6, 241)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)

    def draw(ax, th, om, sig, eps, ratio, title):
        fr = np.array([stats_separable(th, om, e)['Fr'] for e in etas])
        frh = np.array([fr_hopf(stats_separable(th, om, e), sig, eps=eps, ratio=ratio) for e in etas])
        ax.plot(etas, fr, color=BLUE, lw=1.5)
        ax.plot(etas, frh, color=DO, lw=1.5, ls='--')
        ax.set_xscale('log')
        ax.set_xlabel('Frisch elasticity $\\eta$')
        ax.set_title(title)
        return fr, frh

    # left: exponential calibration, the two curves cross
    th, sig, om, ratio = KLS['theta'], KLS['sigma'], KLS['omega'], KLS['ratio']
    ax = axes[0]
    fr, frh = draw(ax, th, om, sig, 1.0, ratio, f"$\\sigma(c^*)={sig}$, $\\pi u'(c^*)/m^*={ratio}$")
    ax.axhline(0.0, color=INK2, lw=0.6)
    ax.set_ylabel('pass-through')
    frH_at = fr_hopf(stats_separable(th, om, etaH), sig, eps=1.0, ratio=ratio)
    ax.plot([etaH], [frH_at], 'o', color=INK, ms=4)
    # below the axis at zero, where both curves are still positive, so that the label cannot be
    # read as naming that horizontal line; the pointer carries no arrowhead
    ax.annotate(f'$\\eta_H={etaH:.3f}$', (etaH, frH_at), xytext=(0.07, -0.08), textcoords='data',
                ha='left', va='center', fontsize=style.ANNOT, color=INK, bbox=LB, arrowprops=style.LEADER)
    ax.text(0.03, 0.96, 'available, $F_r$', transform=ax.transAxes, ha='left', va='top',
            fontsize=style.ANNOT, color=INK, bbox=LB)
    j = len(etas) - 30
    ax.annotate('required, $F_r^H$', (etas[j], frh[j]), xytext=(-4, -4), textcoords='offset points',
                ha='right', va='top', fontsize=style.ANNOT, color=INK, bbox=LB)
    # right: isoelastic baseline, the curves stay apart
    th2, sig2, om2 = BASE['theta'], BASE['sigma'], BASE['omega']
    ax = axes[1]
    fr2, frh2 = draw(ax, th2, om2, sig2, 0.0, 1.0, f'$\\sigma={sig2}$, isoelastic capitalists')
    ax.set_ylabel('pass-through')
    for y, lab in ((th2, f'ceiling $\\theta={th2}$'), (1 / (2 - sig2), 'floor $1/(2-\\sigma)=%.3f$' % (1 / (2 - sig2)))):
        ax.axhline(y, color=INK2, lw=0.6)
        ax.annotate(lab, (etas[0], y), xytext=(4, 3), textcoords='offset points',
                    fontsize=style.ANNOT, color=INK, bbox=LB)
    # to the right, where both curves have flattened and the labels sit clear of them
    j = 180
    ax.annotate('available, $F_r$', (etas[j], fr2[j]), xytext=(0, -5), textcoords='offset points',
                ha='center', va='top', fontsize=style.ANNOT, color=INK, bbox=LB)
    ax.annotate('required, $F_r^H$', (etas[j], frh2[j]), xytext=(0, 9), textcoords='offset points',
                ha='center', fontsize=style.ANNOT, color=INK, bbox=LB)
    ax.set_ylim(-0.05, 1.55)
    style.save(fig, 'fig_cross', FIG)
    macro('frFloor', fmt(1 / (2 - sig2), 3))
    # the LIMITS as eta -> infinity, not the extrema over this figure's grid: the text quotes them
    # as bounds, and the grid's largest eta is 40, where neither has settled
    st_inf = stats_separable(th2, om2, 1e12)
    macro('frIsoLimit', fmt(st_inf['Fr'], 3))
    macro('frHIsoLimit', fmt(fr_hopf(st_inf, sig2), 3))
    macro('frHIsoMax', fmt(float(np.max(frh2)), 3))
    # where the substitution channel alone suffices in the exponential calibration: the smallest
    # Frisch elasticity at which F_r^H is already negative, so that a cycle needs no income effect
    neg = etas[frh < 0]
    macro('etaFrNeg', fmt(float(neg.min()), 2) if len(neg) else 'none')
    numbers['cross'] = dict(etas=etas.tolist(), fr_cara=fr.tolist(), frh_cara=frh.tolist(),
                            fr_iso=fr2.tolist(), frh_iso=frh2.tolist())


# ----------------------------------------------------------------------------------------------
# Figure 7: amplitude and duration against the labour-supply elasticity
# ----------------------------------------------------------------------------------------------
def fig_amplitude(etaH, orbits):
    """Figure 7: the size and the length of the cycles. Left: the orbits of Figure 6 projected into the plane
    of hours and the tax rate, which are both functions of the state and not states themselves.
    Middle: the highest and lowest tax rate on each orbit against the Frisch elasticity at which that
    orbit exists. Right: the period at a Hopf point, which by the closed form depends on the
    determinant alone, against the Frisch elasticity of that Hopf point, for three capital shares."""
    th, sig, om, ratio = KLS['theta'], KLS['sigma'], KLS['omega'], KLS['ratio']
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7), constrained_layout=True)
    amps = sorted(orbits)
    ax = axes[0]
    for a, lw in zip([0.04, 0.08, 0.12], [0.8, 1.3, 1.8]):
        o = orbits[a]
        ax.plot(100 * (np.array(o['l']) - 1.0), 100 * np.array(o['tau']), color=BLUE, lw=lw)
    ax.plot(0, 0, 'o', color=INK2, ms=3)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel('hours, per cent from $l^*$')
    ax.set_ylabel('tax rate $\\tau$ (per cent)')
    ax.set_title('Orbits projected on $(l,\\tau)$')
    ax = axes[1]
    et = np.array([orbits[a]['eta'] for a in amps])
    tmax = np.array([100 * max(orbits[a]['tau']) for a in amps])
    tmin = np.array([100 * min(orbits[a]['tau']) for a in amps])
    ax.plot(et, tmax, 'o-', color=BLUE, lw=1.3, ms=3)
    ax.plot(et, tmin, 's--', color=DO, lw=1.3, ms=3)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.annotate('highest tax', (et[-1], tmax[-1]), xytext=(4, 0), textcoords='offset points',
                fontsize=style.ANNOT, color=INK, bbox=LB)
    ax.annotate('lowest', (et[-1], tmin[-1]), xytext=(4, 0), textcoords='offset points',
                fontsize=style.ANNOT, color=INK, bbox=LB)
    ax.set_xlabel('Frisch elasticity $\\eta$ of the orbit')
    ax.set_ylabel('tax rate $\\tau$ (per cent)')
    ax.set_title('Amplitude')
    ax = axes[2]
    etas = np.logspace(-1.3, 1.6, 241)
    for t, ls, lw in ((0.25, '-.', 1.1), (th, '-', 1.5), (0.40, '--', 1.3)):
        per = np.array([period_hopf(kappa_d(stats_separable(t, om, e), sig)[1]) / RHO for e in etas])
        ax.plot(etas, per, color=BLUE if t == th else INK, lw=lw, ls=ls)
        ax.annotate(f'$\\theta={t:g}$', (etas[-1], per[-1]), xytext=(-2, 4),
                    textcoords='offset points', ha='right', va='bottom',
                    fontsize=style.ANNOT, color=INK, bbox=LB)
    pH = period_hopf(kappa_d(stats_separable(th, om, etaH), sig)[1]) / RHO
    ax.plot([etaH], [pH], 'o', color=INK, ms=4)
    ax.set_xscale('log')
    ax.set_xlabel('Frisch elasticity $\\eta$')
    ax.set_ylabel('period (years)')
    ax.set_title('Duration at a Hopf point')
    style.save(fig, 'fig_amplitude', FIG)
    # the period along the branch of orbits is nearly invariant; the amplitude is not
    T = np.array([orbits[a]['T'] for a in amps])
    macro('orbPeriodSpread', fmt(100 * (T.max() - T.min()) / T.min(), 1))
    # How much of the period is spent taxing rather than subsidising. The amplitude is asymmetric,
    # the tax reaching further than the subsidy; the time shares run the other way, and asserting
    # the first without measuring the second is how the text came to say the opposite of the truth.
    for a, key in ((0.08, 'Eight'), (amps[-1], 'Top')):
        tau = np.asarray(orbits[a]['tau'])
        macro('orbTaxShare' + key, fmt(100.0 * float(np.mean(tau > 0)), 0))
    macro('orbEtaLow', fmt(float(et.min()), 3))
    macro('orbSwingLow', fmt(float(tmax[0] - tmin[0]), 1))
    macro('orbSwingHigh', fmt(float(tmax[-1] - tmin[-1]), 1))
    macro('orbHoursHigh', fmt(float(100 * (np.max(orbits[amps[-1]]['l']) - 1.0)), 2))
    macro('orbHoursLow', fmt(float(100 * (1.0 - np.min(orbits[amps[-1]]['l']))), 2))
    # hours on the orbit of eight per cent amplitude, the orbit whose tax swing the abstract quotes:
    # the abstract's claim that hours move by less than one per cent is about that orbit and must be
    # read off that orbit, not off the largest one computed.
    macro('orbHoursEightUp', fmt(float(100 * (np.max(orbits[0.08]['l']) - 1.0)), 2))
    macro('orbHoursEightDown', fmt(float(100 * (1.0 - np.min(orbits[0.08]['l']))), 2))
    # the widest hours movement over the branch, which bounds every orbit on it
    rng = max(100 * (np.max(orbits[a]['l']) - np.min(orbits[a]['l'])) for a in amps)
    macro('orbHoursWidest', fmt(float(rng), 2))
    # the duration of the cycle shortens as hours become more elastic
    p_lo = period_hopf(kappa_d(stats_separable(th, om, 1e-3), sig)[1]) / RHO
    p_hi = period_hopf(kappa_d(stats_separable(th, om, 1e9), sig)[1]) / RHO
    macro('periodHopfExog', fmt(p_lo, 0))
    macro('periodHopfInf', fmt(p_hi, 0))
    macro('periodHopfCut', fmt(100 * (p_lo - p_hi) / p_lo, 0))
    numbers['amplitude'] = dict(eta=et.tolist(), taumax=tmax.tolist(), taumin=tmin.tolist(), T=T.tolist())


# ----------------------------------------------------------------------------------------------
# The bias a cycle requires, with and without the labour margin (quoted in Section 6)
# ----------------------------------------------------------------------------------------------
def bias_window():
    """How much the labour margin cuts the welfare bias a cycle requires. For exponential
    capitalists the completely unstable region is R > R_H(eta), and R_H falls with eta, so the
    margin lowers the bias needed. The cut from exogenous labour to the limit of perfectly elastic
    hours is reported at three capital shares."""
    sig, om = KLS['sigma'], KLS['omega']
    rows = []
    for th in (0.25, KLS['theta'], 0.40):
        r0 = ratio_hopf(stats_exogenous(th, om), sig)
        ri = ratio_hopf(stats_separable(th, om, 1e9), sig)
        rows.append((th, r0, ri, 100 * (r0 - ri) / r0))
    numbers['bias_window'] = rows
    for th, r0, ri, cut in rows:
        if th == KLS['theta']:
            macro('biasCutPct', fmt(cut, 0))
    grid = []
    for th in np.linspace(0.20, 0.50, 61):
        r0 = ratio_hopf(stats_exogenous(th, om), sig)
        ri = ratio_hopf(stats_separable(th, om, 1e12), sig)
        grid.append(100 * (r0 - ri) / r0)
    grid = np.array(grid)
    assert np.all(np.diff(grid) > 0), 'the cut is not monotone in the capital share'
    numbers['bias_cut_grid'] = dict(theta=np.linspace(0.20, 0.50, 61).tolist(), cut=grid.tolist())
    macro('biasCutLow', fmt(float(grid.min()), 0))
    macro('biasCutHigh', fmt(float(grid.max()), 0))
    macro('biasCutThetaLow', fmt(0.20, 2))
    macro('biasCutThetaHigh', fmt(0.50, 2))
    # the Frisch elasticity at which the frontier is crossed, at the second capital share
    th2 = ALT_THETA
    etaH2 = hopf_in_parameter(lambda e: kd_cara(e, th2, om, sig, KLS['ratio']), 0.005, 5.0)
    macro('etaHAlt', fmt(etaH2, 3))
    return rows


# ----------------------------------------------------------------------------------------------
# A computed cycle with a government biased towards workers
# ----------------------------------------------------------------------------------------------
def subsistence_cycle():
    """One row of Table 2 carried through to a periodic orbit. Capitalists have a subsistence level
    of consumption, so that eps < 0, and the government values workers' marginal consumption more
    than capitalists', which is the bias a redistributive government would be expected to have and
    the reverse of the exponential calibration. The Hopf elasticity is located by bisection, the
    pure imaginary pair is read off the Jacobian of the full model rather than the closed forms, and
    the orbits are verified by integrating the vector field over one period from a point of each."""
    th, om, sg = KLS['theta'], KLS['omega'], SUB_SIGMA
    share, ratio = SUB_CYCLE['share'], SUB_CYCLE['ratio']
    eps = -share / (1.0 - share)
    etaH = hopf_in_parameter(lambda e: kappa_d(stats_separable(th, om, e), sg, eps=eps, ratio=ratio),
                             0.01, 500.0)
    kap, d = kappa_d(stats_separable(th, om, etaH), sg, eps=eps, ratio=ratio)
    assert abs(hopf_margin(kap, d)) < 1e-9 and kap > 0, (kap, d)
    e = make_economy(RHO, th, sg, 1.0, 'separable', omega=om, eta=etaH, subs_share=share, ratio=ratio)
    ss = e.steady_state()
    # the calibration is what it claims to be, read back off the model
    assert abs(e.u.sigma(ss['c']) - sg) < 1e-10
    assert abs(e.u.eps_at(ss['c']) - eps) < 1e-10
    assert abs(e.pi * e.u.up(ss['c']) / ss['m'] - ratio) < 1e-10
    ev = np.linalg.eigvals(e.jacobian())
    j = np.argsort(np.abs(ev.real))
    assert abs(ev[j[0]].real) < 1e-8 * RHO and abs(ev[j[1]].real) < 1e-8 * RHO, ev
    freq = abs(ev[j[0]].imag) / RHO
    branch, closure, orb = [], [], {}
    guess = None
    for a in (0.01, 0.02, 0.04, 0.06, 0.08):
        sol = periodic_orbit_branch(e, a * ss['k'], param='eta', n=160, tol=1e-7, guess=guess)
        assert sol.status == 0, (a, sol.message)
        Y = sol.sol(np.linspace(0, 1, 401))
        e.V.eta = sol.p[1]; e.V.normalise(ss['w'], ss['cL'], ss['l'])
        det = path_details(e, Y.T)
        iv = solve_ivp(lambda t, x: e.G(x), (0.0, sol.p[0]), sol.sol(0.0), rtol=1e-10, atol=1e-13,
                       dense_output=True)
        assert iv.success, (a, iv.message)
        sv = np.linspace(0, 1, 101)
        closure.append(float(np.max(np.abs(iv.sol(sv * sol.p[0]) - sol.sol(sv)) / np.abs(ss['x'])[:, None])))
        e.V.eta = etaH; e.V.normalise(ss['w'], ss['cL'], ss['l'])
        branch.append((a, sol.p[0], sol.p[1], float(det['tau'].max()), float(det['tau'].min()),
                       float(det['l'].max() / ss['l']), float(det['l'].min() / ss['l'])))
        orb[a] = dict(k=(Y[0] / ss['k']).tolist(), tau=det['tau'].tolist(),
                      l=(det['l'] / ss['l']).tolist())
        guess = (sol.sol(np.linspace(0, 1, 160)), list(sol.p))
    numbers['subs_cycle'] = dict(etaH=etaH, kappa=kap, d=d, freq=freq, branch=branch, closure=closure,
                                 share=share, ratio=ratio, sigma_c=sg, sigma0=sg * (1 - share))
    # Figure 8: the cycle of the case the sign condition points to, which the paper reported in
    # numbers only. Capital and the tax on the left, hours and the tax on the right, as in Figure 7.
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.7), constrained_layout=True)
    for a, lw in zip((0.02, 0.04, 0.08), (0.8, 1.3, 1.8)):
        if a not in orb:
            continue
        o = orb[a]
        axes[0].plot(100 * (np.array(o['k']) - 1.0), 100 * np.array(o['tau']), color=BLUE, lw=lw)
        axes[1].plot(100 * (np.array(o['l']) - 1.0), 100 * np.array(o['tau']), color=BLUE, lw=lw)
    for ax, xl, ttl in ((axes[0], 'capital, per cent from $k^*$', 'Capital and the tax'),
                        (axes[1], 'hours, per cent from $l^*$', 'Hours and the tax')):
        ax.plot(0, 0, 'o', color=INK2, ms=3)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xlabel(xl); ax.set_title(ttl)
    axes[0].set_ylabel('tax rate $\\tau$ (per cent)')
    style.save(fig, 'fig_subs', FIG)
    macro('subsEtaH', fmt(etaH, 3))
    macro('subsCycleShare', fmt(share, 1))
    macro('subsCycleRatio', fmt(ratio, 1))
    macro('subsCycleBias', fmt(1.0 / ratio, 2))
    macro('subsSigmaStar', fmt(sg, 2))
    macro('subsSigmaZero', fmt(sg * (1 - share), 3))
    macro('subsPeriodH', fmt(period_hopf(d) / RHO, 0))
    a, T, eta_a, tmax, tmin, lmax, lmin = branch[-1]
    macro('subsOrbAmp', fmt(100 * a, 0))
    macro('subsOrbEta', fmt(eta_a, 3))
    macro('subsOrbT', fmt(T, 0))
    macro('subsOrbTauMax', fmt(100 * tmax, 1))
    macro('subsOrbTauMin', fmt(-100 * tmin, 1))
    macro('subsOrbHours', fmt(100 * max(lmax - 1.0, 1.0 - lmin), 2))
    macro('subsClosure', fmt_pow(max(closure)))
    Tb = np.array([b[1] for b in branch])
    macro('subsPeriodSpread', fmt(100 * (Tb.max() - Tb.min()) / Tb.min(), 0))
    sl = [b[0] ** 2 / (etaH - b[2]) for b in branch]
    macro('subsSlopeOne', fmt(sl[0], 4))
    macro('subsSlopeLast', fmt(sl[-1], 4))
    return etaH


# ----------------------------------------------------------------------------------------------
def write_macros():
    """Write out/macros/numbers.tex, every number the text of the paper quotes, and out/data/numbers.json,
    the same results at full precision. The baseline parameters are appended as macros too, so that the
    text and the code cannot drift apart."""
    with open(os.path.join(MAC, 'numbers.tex'), 'w') as f:
        f.write('% generated by code/scripts/run_all.py\n')
        for k, v in macros.items():
            f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
    # baseline parameters as macros
    with open(os.path.join(MAC, 'numbers.tex'), 'a') as f:
        f.write(f'\\newcommand{{\\baseTheta}}{{{BASE["theta"]}}}\n\\newcommand{{\\baseSigma}}{{{BASE["sigma"]}}}\n')
        f.write(f'\\newcommand{{\\baseOmega}}{{{BASE["omega"]:g}}}\n\\newcommand{{\\baseRho}}{{{RHO}}}\n')
        f.write(f'\\newcommand{{\\klsOmega}}{{{KLS["omega"]:g}}}\n\\newcommand{{\\klsRatio}}{{{KLS["ratio"]}}}\n')
        f.write(f'\\newcommand{{\\klsSigma}}{{{KLS["sigma"]}}}\n\\newcommand{{\\altTheta}}{{{ALT_THETA}}}\n')
        f.write(f'\\newcommand{{\\baseRhoPct}}{{{100 * RHO:g}}}\n')   # rho as a percentage, for prose
        f.write(f'\\newcommand{{\\pathRatio}}{{{PATH_RATIO}}}\n')
    with open(os.path.join(DAT, 'numbers.json'), 'w') as f:
        json.dump(numbers, f, indent=1, default=float)


if __name__ == '__main__':
    t0 = time.time()
    table_iso(); print('table_iso', round(time.time() - t0))
    etaH = table_cara(); print('table_cara', round(time.time() - t0))
    table_sub(); print('table_sub', round(time.time() - t0))
    fig_plane(etaH); print('fig_plane', round(time.time() - t0))
    fig_map(); print('fig_map', round(time.time() - t0))
    fig_frontier(); print('fig_frontier', round(time.time() - t0))
    fig_paths(); print('fig_paths', round(time.time() - t0))
    orbits = fig_cycle(etaH); print('fig_cycle', round(time.time() - t0))
    lyap_hopf(etaH); print('lyap_hopf', round(time.time() - t0))
    fig_regimes(etaH, orbits); print('fig_regimes', round(time.time() - t0))
    fig_tradeoff(etaH); print('fig_tradeoff', round(time.time() - t0))
    fig_cross(etaH); print('fig_cross', round(time.time() - t0))
    fig_amplitude(etaH, orbits); print('fig_amplitude', round(time.time() - t0))
    bias_window(); print('bias_window', round(time.time() - t0))
    subsistence_cycle(); print('subsistence_cycle', round(time.time() - t0))
    write_macros()
    print('macros:', len(macros), 'written; total time', round(time.time() - t0), 's')
