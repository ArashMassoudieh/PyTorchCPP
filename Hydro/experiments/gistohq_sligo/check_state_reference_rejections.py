#!/usr/bin/env python3
"""Development-only corrupted bundle checks, no optimizer/training calls."""
import csv,hashlib,json,shutil,subprocess,os,argparse
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def refresh(bundle,name):
    p=bundle/'artifact_manifest.csv';rows=list(csv.reader(p.open()))
    for row in rows[1:]:
        if row[0]==name:row[1]=str((bundle/name).stat().st_size);row[2]=sha(bundle/name)
    with p.open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('bundle',type=Path);ap.add_argument('verifier',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();a.output.mkdir(exist_ok=False);results=[]
    for case,expected in [('schema','reference schema mismatch'),('relabel_legacy','Forecast checkpoint format mismatch'),('unknown_recipe','Unknown forecast reference recipe')]:
        b=a.output/case;shutil.copytree(a.bundle,b)
        if case=='schema':name='hydrofusion_reference_schema.txt';(b/name).write_text((b/name).read_text().replace('fast_rate_per_hour=0.1','fast_rate_per_hour=0.9'))
        else:
            name='experiment_config.json';c=json.loads((b/name).read_text());c['hydrofusion_reference_recipe']='legacy_reference_v1' if case=='relabel_legacy' else 'unknown_recipe';(b/name).write_text(json.dumps(c,indent=2)+'\n')
        refresh(b,name)
        p=subprocess.run([str(a.verifier),str(b),str(a.output/(case+'.csv'))],env=dict(os.environ,OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
        (a.output/(case+'.log')).write_text(p.stdout)
        assert p.returncode!=0 and expected in p.stdout,(case,p.returncode,p.stdout)
        results.append({'case':case,'exit_code':p.returncode,'rejection':p.stdout.strip()})
    (a.output/'completion.json').write_text(json.dumps({'status':'ALL_REJECTED','new_fits':0,'cases':results},indent=2)+'\n');print(results)
if __name__=='__main__':main()
