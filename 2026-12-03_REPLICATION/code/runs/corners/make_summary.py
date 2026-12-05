"""Table 1 of the note: verdict at each bias R, by family, sigma and eta (out/table_summary.md)."""
import json
import make_map as M
RS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.35, 1.5, 1.9]
SYM = {'rest': 'I', 'corner': '**K**', 'cycle0': '**Z**', 'unresolved': '?'}
rows = {}
for d in M.best(lambda s: 'kls' not in s and 'ctop' not in s and s.get('omega', 1) == 1 and s.get('theta', .3) == .3):
    s = d['spec']
    if s['R'] not in RS: continue
    v, conf = M.verdict(d)
    rows.setdefault((-s['eps'], s.get('eta', 0), s['sig']), {})[s['R']] = SYM[v]+('+' if conf else '')
FAM = {1: 'exponential', 0.5: 'HARA, cbar = −c*', 0: 'isoelastic', -1: 'subsistence'}
with open(M.D+'/table_summary.md', 'w') as f:
    f.write('| ε (family) | η | σ(c*) | ' + ' | '.join(f'R = {r:g}' for r in RS) + ' |\n|' + '---|'*(3+len(RS)) + '\n')
    for (me, eta, sig), r in sorted(rows.items()):
        f.write(f"| {-me:g} ({FAM[-me]}) | {eta:g} | {sig:g} | " + ' | '.join(r.get(x, ' ') for x in RS) + ' |\n')
print(open(M.D+'/table_summary.md').read())
