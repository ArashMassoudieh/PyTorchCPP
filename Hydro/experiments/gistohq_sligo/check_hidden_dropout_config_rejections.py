#!/usr/bin/env python3
"""Real CLI must reject malformed/unsupported dropout before any fitting."""
import argparse,json,subprocess,os
from pathlib import Path
from verify_one_year_inner_reliability import sha
p=argparse.ArgumentParser();p.add_argument('binary',type=Path);p.add_argument('base',type=Path);p.add_argument('dispatch',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(exist_ok=False);a.dispatch.mkdir(exist_ok=False);base=json.loads(a.base.read_text());cases=[('negative',-.1),('too_large',.9),('string','0.2'),('null',None),('boolean',True)];done=[]
for name,value in cases:
 c=dict(base,experiment_id='bad_dropout_'+name,hydrofusion_hidden_dropout=value);cfg=a.dispatch/(name+'.json');cfg.write_text(json.dumps(c)+'\n');batch=cfg.with_suffix('.batch');batch.write_text('ffn_physical_forecast '+cfg.name+'\n');run=subprocess.run([str(a.binary),str(batch),str(a.output/name)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=dict(os.environ,OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''),timeout=60);(a.output/(name+'.log')).write_text(run.stdout);assert run.returncode!=0 and ('hydrofusion_hidden_dropout' in run.stdout or 'dropout' in run.stdout);assert not list((a.output/name).rglob('models.csv')) if (a.output/name).exists() else True;done.append(dict(case=name,returncode=run.returncode,config_sha=sha(cfg)))
(a.output/'completion.json').write_text(json.dumps(dict(status='ALL_REJECTED_BEFORE_EXPORT',cases=done,new_fits=0,binary_sha=sha(a.binary)),indent=2)+'\n');print('PASS5 malformed-dropout CLI rejections')
