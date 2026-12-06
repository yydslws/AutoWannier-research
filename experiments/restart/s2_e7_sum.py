import csv,glob,statistics as st,sys
rows=[]
for f in glob.glob('e7_results/recovered/e7R_*.csv')+glob.glob('e7_results/e7_D_*_s*.csv')+glob.glob('e7_results/e7_A.csv'):
    rows+=list(csv.DictReader(open(f)))
DEDUP={'Sb2S3','Ti2CO2','ZnPS3','ZrNCl'}
rows=[r for r in rows if not (r['material'] in DEDUP and r['shell']=='2')]
M=['B0-rfull','C1o+r','C1-reg-sel','J1-sel','J1R-sel','J2-sel','P2','P3-full','P4']
D={}
for r in rows: D[(r['material'],r['shell'],r['model'],r['quantity'])]=r
groups=sorted({(r['material'],r['shell'],r['centro']) for r in rows})
print('groups',len(groups),groups)
def g(m,s,mod,q,k='rel_rms_pct'):
    r=D.get((m,s,mod,q)); return float(r[k]) if r and r[k] not in ('','nan') else None
def h(x): return float('nan') if x is None else x
nc=[x for x in groups if x[2]=='False']; ce=[x for x in groups if x[2]=='True']
print('\nmedian over groups: band_all/Ef2 meV | v2_cv% | omega_occ% (noncentro) | omega rms%(med pt%) noncentro')
for mod in M:
    ba=[g(m,s,mod,'v2_cv','band_all_meV') for m,s,c in groups]; be=[g(m,s,mod,'v2_cv','band_Ef2_meV') for m,s,c in groups]
    v=[g(m,s,mod,'v2_cv') for m,s,c in groups]; oo=[g(m,s,mod,'omega_occ') for m,s,c in nc]
    om=[g(m,s,mod,'omega') for m,s,c in nc]; omp=[g(m,s,mod,'omega','med_rel_pct') for m,s,c in nc]
    f=lambda L:'%.3g'%st.median([x for x in L if x is not None]) if any(x is not None for x in L) else '-'
    print(f'{mod:12s} {f(ba)} / {f(be)} | {f(v)} | {f(oo)} | {f(om)} ({f(omp)})')
print('\nper group')
for m,s,c in groups:
    print(f'--- {m} s{s} centro={c}')
    for mod in M:
        # centro rows store absolute RMS in 'omega_occ_abs' (truth = 0); noncentro rows store rel% in 'omega_occ'
        oo_abs=g(m,s,mod,'omega_occ_abs') if c=='True' else (g(m,s,mod,'omega_occ') or 0)*(g(m,s,mod,'omega_occ','ref_rms') or 0)/100
        print(f'  {mod:12s} band {g(m,s,mod,"v2_cv","band_all_meV"):8.3f}/{g(m,s,mod,"v2_cv","band_Ef2_meV"):7.3f}  v2cv {g(m,s,mod,"v2_cv"):8.3f}  omega {h(g(m,s,mod,"omega")):9.3f} (med {h(g(m,s,mod,"omega","med_rel_pct")):7.2f})  occ {h(g(m,s,mod,"omega_occ")):10.3f} abs {oo_abs:.2e} ref {g(m,s,mod,"omega_occ","ref_rms")}')
def wins(a,b,q,k='rel_rms_pct',G=groups):
    w=t=0
    for m,s,c in G:
        x,y=g(m,s,a,q,k),g(m,s,b,q,k)
        if x is None or y is None: continue
        t+=1; w+= x<y
    return f'{w}/{t}'
print('\nwins J1R vs')
for b in ['B0-rfull','P4','J2-sel','P2','J1-sel','C1o+r']:
    print(b,'band',wins('J1R-sel',b,'v2_cv','band_all_meV'),'v2cv',wins('J1R-sel',b,'v2_cv'),'omega(nc)',wins('J1R-sel',b,'omega',G=nc),'omega med(nc)',wins('J1R-sel',b,'omega','med_rel_pct',G=nc),'occ(nc)',wins('J1R-sel',b,'omega_occ',G=nc))

print('\ncentro omega_occ_abs (truth=0): min-max / median')
for mod in M:
    L=[g(m,s,mod,'omega_occ_abs') for m,s,c in ce]; L=[x for x in L if x is not None]
    if L: print(f'{mod:12s} {min(L):.4f}-{max(L):.4f} / {st.median(L):.4f}  n={len(L)}  worse_than_B0={sum(g(m,s,mod,"omega_occ_abs")>g(m,s,"B0-rfull","omega_occ_abs") for m,s,c in ce)}')
