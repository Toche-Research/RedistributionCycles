"""Counts for the note: verdicts against inequality (C), all resolved economies of the map (out/counts.json)."""
import json, collections
import make_map as M
rows = M.best(lambda s: 'kls' not in s and 'ctop' not in s)
cnt = collections.Counter()
lst = collections.defaultdict(list)
for d in rows:
    v, conf = M.verdict(d)
    if v == 'unresolved': cnt['unresolved'] += 1; continue
    C = d['C_lhs'] <= d['C_rhs']
    H = d['arrow_max_eig'] is not None and d['arrow_max_eig'] <= 1e-9
    cnt[(v, 'C holds' if C else 'C fails')] += 1
    cnt[(v, 'H0 concave at x*' if H else 'H0 not concave')] += 1
    if not H and v == 'rest': lst['interior where H0 not concave'].append((d['spec']['eps'], d['spec']['sig'], d['spec']['R'], d['spec'].get('eta', 0), d['spec'].get('omega', 1)))
    if H and v != 'rest': lst['floor where H0 concave'].append((d['spec']['eps'], d['spec']['sig'], d['spec']['R'], d['spec'].get('eta', 0)))
out = {str(k): v for k, v in cnt.items()}; out.update({k: v for k, v in lst.items()})
json.dump(out, open(M.D+'/counts.json', 'w'), indent=1)
for k, v in out.items(): print(k, v if not isinstance(v, list) else len(v))
print(lst['floor where H0 concave'])
