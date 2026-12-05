import json, glob, sys
for f in sorted(glob.glob('out/h2_'+sys.argv[1]+'*.json')):
    d = json.load(open(f))
    print(d['scheme'], d['coord'], d['n'], d.get('cmode',''), d['rbmin'], 'W %.5f c0 %.4f tau0 %.3f Vss %.4f rest %.4f sim %.4f lowc %s %.3f latek %s latec %s edge %.2f %.2f it %d %.0fs' % (
        d['W_hjb'], d['c0'], d['tau0'], d['V_kstar_cstar'], d['W_rest'], d['W_sim'], d['first_low_c'], d['share_low_c_after300'],
        [round(x, 3) for x in d['late_k']], [round(x, 3) for x in d['late_c']], d['near_Zedge'], d['near_Ytop'], d['iters'], d['seconds']), f.split('_')[-1])
