#!/usr/bin/env python3
"""Zero-fit descriptive decomposition of the verified 2018 batch (common 2018 rows). Units: mm/h runoff depth rate.
Onset hours: observed > 1.5 x origin discharge and > 0.5 mm/h. Rate buckets from the audited pre-issue rain sidecar."""
import csv,json,statistics as st,sys
from pathlib import Path
BASE=Path('/home/arash/Dropbox/HydroPINN paper');R=BASE/'results/hydrofusion_multi_year_2018_scaling_20261201'
ARMS=['train2015','train2015_2016','train2015_2017'];FAM=['ffn_causal_forecast','ffn_physical_forecast','lstm_hydrofusion','lstm_physical_forecast']
sup={a:[z for z in csv.DictReader((R/f'support_{a}.csv').open()) if z['split']=='validation'] for a in ARMS}
obs={int(z['target_x']):float(z['observed']) for z in sup['train2015_2017']};pers={int(z['target_x']):float(z['persistence']) for z in sup['train2015_2017']}
common=sorted(obs);rain={}
for z in csv.DictReader(open(BASE/'data/hydrofusion_multi_year_2018_inputs_20261201_b/preissue_rain.csv',newline='')):
    if z['usable']=='1':rain[int(z['target_x'])]=float(z['rate_mm_h'])
def pred(arm,f,seeds=(42,43,44)):
    L=[{int(z['x']):float(z['predicted']) for z in csv.DictReader((R/'fits'/f'm2018_{arm}_{f}_s{s}'/'validation_predictions.csv').open())} for s in seeds]
    return [{x:l[x] for x in common} for l in L]
def nse(p):m=st.mean(obs.values());return 1-sum((obs[x]-p[x])**2 for x in common)/sum((obs[x]-m)**2 for x in common)
o=[obs[x] for x in common];sdo=st.pstdev(o);mo=st.mean(o)
print('common 2018 rows',len(common),'persistence NSE %.3f'%nse(pers),'persistence bias %.1f%%'%(100*(sum(pers[x] for x in common)-sum(o))/sum(o)))
on=[x for x in common if obs[x]>1.5*pers[x] and obs[x]>0.5];hi=[x for x in common if x in rain and rain[x]>=10];vh=[x for x in common if x in rain and rain[x]>=20]
print('onset hours',len(on),'hours origin rate>=10:',len(hi),'>=20:',len(vh),' persistence SSE on onset %.1f'%sum((obs[x]-pers[x])**2 for x in on))
print('arm family | NSE  alpha  r  beta | seedNSE min..max | onset SSE share, NSE if onset perfect | SSE share rate>=10; mean dQ obs/pred(>=10) | onset SSE')
for arm in ARMS:
    for f in FAM:
        P=pred(arm,f);e={x:st.mean(p[x] for p in P) for x in common};pp=[e[x] for x in common]
        a=st.pstdev(pp)/sdo;r=st.correlation(o,pp);b=st.mean(pp)/mo;sse=sum((obs[x]-e[x])**2 for x in common);var=sum((v-mo)**2 for v in o)
        so=sum((obs[x]-e[x])**2 for x in on);sh=sum((obs[x]-e[x])**2 for x in hi)
        seeds=[nse(p) for p in P]
        print(f'{arm:15s} {f[:20]:20s} | {1-sse/var:.3f} a={a:.2f} r={r:.3f} b={b:.2f} | {min(seeds):.3f}..{max(seeds):.3f} | share {so/sse:.2f} perfect {1-(sse-so)/var:.3f} | hi share {sh/sse:.2f} dQ obs {st.mean(obs[x]-pers[x] for x in hi):+.2f} pred {st.mean(e[x]-pers[x] for x in hi):+.2f} | onsetSSE {so:.0f}')
pk=max(common,key=lambda x:obs[x]);print('2018 peak target x',pk,'obs %.2f persistence %.2f'%(obs[pk],pers[pk]))
for arm in ARMS:
    print(arm,'peak preds',' '.join(f'{f[:9]} %.2f'%st.mean(p[pk] for p in pred(arm,f)) for f in FAM))
