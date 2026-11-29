#!/usr/bin/env python3
"""Reject corrupted normalization in copies of fabricated bundles; zero fits."""
import argparse,csv,json,os,shutil,struct,subprocess,zipfile
from pathlib import Path
from inspect_forecast_head_bounds import ArchiveReader
from check_state_reference_rejections import sha,refresh

def main():
    ap=argparse.ArgumentParser();ap.add_argument('bundle',type=Path);ap.add_argument('verifier',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();a.output.mkdir(exist_ok=False);results=[]
    for case,value,expected in [('negative',-1.,'Missing/invalid TRAIN-only log loss scale'),('wrong_positive',123.,'Shared log scale differs'),('relabel',None,'Forecast checkpoint format mismatch')]:
        b=a.output/case;shutil.copytree(a.bundle,b)
        if value is None:
            p=b/'experiment_config.json';c=json.loads(p.read_text());c['hydrofusion_objective']='log_flow_mse_v2';p.write_text(json.dumps(c,indent=2)+'\n');refresh(b,p.name)
        else:
            rows=list(csv.DictReader((b/'models.csv').open()));assert len(rows)==1;p=b/rows[0]['file']
            with zipfile.ZipFile(p) as z:
                r=ArchiveReader(z).load();raw=r.training_log_scale.storage[1];members=[(i,z.read(i.filename)) for i in z.infolist()]
            names=[i.filename for i,v in members if i.filename.startswith('archive/data/') and v==raw];assert len(names)==1 and len(raw)==8
            temp=p.with_suffix('.tmp')
            with zipfile.ZipFile(temp,'w') as z:
                for i,v in members:z.writestr(i,struct.pack('<d',value) if i.filename==names[0] else v)
            temp.replace(p);old=rows[0]['sha256'];rows[0].update(sha256=sha(p),size_bytes=str(p.stat().st_size))
            with (b/'models.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
            meta=b/'hydrofusion_metadata.txt';meta.write_text(meta.read_text().replace(old,sha(p)))
            for name in [rows[0]['file'],'models.csv',meta.name]:refresh(b,name)
        run=subprocess.run([str(a.verifier),str(b),str(a.output/(case+'.csv'))],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=dict(os.environ,OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''),timeout=120)
        (a.output/(case+'.log')).write_text(run.stdout);assert run.returncode!=0 and expected in run.stdout,(case,run.returncode,run.stdout)
        results.append({'case':case,'exit_code':run.returncode,'expected':expected})
    (a.output/'completion.json').write_text(json.dumps({'status':'ALL_REJECTED','fits':0,'cases':results},indent=2)+'\n');print(results)
if __name__=='__main__':main()
