#!/usr/bin/env python3
"""One claimed synthetic development fit; never real inputs or retry/overwrite."""
import argparse,csv,hashlib,json,math,os,subprocess,time,resource
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_bundle(root):
    bundle=root/'fixture_b_ffn_capture'
    c=json.loads((bundle/'experiment_config.json').read_text())
    rows=list(csv.DictReader((bundle/'hf_q2_declared_test_predictions.csv').open()))
    assert [int(z['target_x']) for z in rows]==list(range(245,281)), 'Exact synthetic support mismatch'
    fast=float(c['storage_coeff']);slow=float(c['lambda_decay']);frac=float(c['runoff_coeff']);gain=float(c['forcing_gain'])
    sf=ss=0.;baseline={}
    for h in range(300):
        rain=max(0.,.1+.01*(h%7)-.04)*gain
        sf=math.exp(-fast)*sf+(-math.expm1(-fast))*frac*rain/fast
        ss=math.exp(-slow)*ss+(-math.expm1(-slow))*(1-frac)*rain/slow
        baseline[h]=fast*sf+slow*ss
    learned=[];truth=[];error=0.
    for z in rows:
        o=int(z['origin_x']);x=int(z['target_x']);q=float(z['y_pred'])
        assert x==o+1 and math.isfinite(q) and q>=0
        correction=.4*(.1+.01*(o%7));learned.append(q-baseline[o]);truth.append(correction)
        error+=abs(q-(baseline[o]+correction))
    ma=sum(learned)/len(rows);mb=sum(truth)/len(rows)
    corr=sum((x-ma)*(y-mb) for x,y in zip(learned,truth))/math.sqrt(sum((x-ma)**2 for x in learned)*sum((y-mb)**2 for y in truth))
    ratio=error/sum(abs(x) for x in truth)
    assert math.isfinite(corr) and corr>.8 and ratio<.25,(corr,ratio)
    return {'rows':len(rows),'correction_pearson':corr,'correction_error_ratio':ratio}

def limits():
    resource.setrlimit(resource.RLIMIT_AS,(12*1024**3,12*1024**3))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('evidence',type=Path);ap.add_argument('--train',type=Path);ap.add_argument('--reload',type=Path);ap.add_argument('--stage',choices=['train','verify'],required=True);ap.add_argument('--verification-id',default='reload');a=ap.parse_args()
    if not a.verification_id or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for c in a.verification_id):ap.error('Invalid verification id')
    a.evidence.mkdir(parents=True,exist_ok=True)
    root=a.evidence/'bundle_run';env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
    if a.stage=='train':
        if not a.train:ap.error('--train required')
        with (a.evidence/'launch_claim.json').open('x') as f:json.dump({'fits':1,'seed':42,'epochs':150,'synthetic_only':True,'train_sha':sha(a.train),'time':time.time()},f,indent=2)
        try:
            with (a.evidence/'train.log').open('x') as out:subprocess.run([str(a.train),str(root)],env=env,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=1800,preexec_fn=limits)
            metrics=check_bundle(root)
            artifacts={str(p.relative_to(a.evidence)):sha(p) for p in root.rglob('*') if p.is_file()}
            with (a.evidence/'train_completion.json').open('x') as f:json.dump({'status':'TRAIN_AND_CORRECTION_PASS_RELOAD_PENDING','checks':metrics,'artifacts':artifacts},f,indent=2)
        except Exception as e:
            with (a.evidence/'train_failure.json').open('x') as f:json.dump({'error':repr(e),'no_retry':True},f)
            raise
    else:
        if not a.reload:ap.error('--reload required')
        saved=json.loads((a.evidence/'train_completion.json').read_text())
        for name,digest in saved['artifacts'].items():
            if sha(a.evidence/name)!=digest:raise ValueError('Artifact changed before verification: '+name)
        with (a.evidence/(a.verification_id+'_claim.json')).open('x') as f:json.dump({'reload_sha':sha(a.reload),'time':time.time(),'new_fits':0},f,indent=2)
        try:
            with (a.evidence/(a.verification_id+'.log')).open('x') as out:subprocess.run([str(a.reload),str(root)],env=env,stdout=out,stderr=subprocess.STDOUT,check=True,timeout=1800,preexec_fn=limits)
            metrics=check_bundle(root)
            with (a.evidence/(a.verification_id+'_completion.json')).open('x') as f:json.dump({'status':'SYNTHETIC_ACCEPTANCE_PASS_NOT_REAL_SKILL','checks':metrics,'artifacts':saved['artifacts']},f,indent=2)
        except Exception as e:
            with (a.evidence/(a.verification_id+'_failure.json')).open('x') as f:json.dump({'error':repr(e),'new_fits':0},f)
            raise
if __name__=='__main__':main()
