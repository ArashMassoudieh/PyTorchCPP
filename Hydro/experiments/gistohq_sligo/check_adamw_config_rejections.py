#!/usr/bin/env python3
"""Real CLI invalid optimizer/domain checks; fabricated inputs, no optimizer step."""
import argparse,json,os,subprocess
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('binary',type=Path);ap.add_argument('templates',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--dispatch',type=Path,required=True);a=ap.parse_args();a.output.mkdir(exist_ok=False);a.dispatch.mkdir(exist_ok=False);results=[]
    for case,f,changes,expected in [('physical','pinn_causal_forecast',{'optimizer':'adamw','weight_decay':.1},'AdamW forecast requires development-only neural rain recipe'),('nondevelopment','ffn_causal_forecast',{'optimizer':'adamw','weight_decay':.1,'hydrofusion_development_only':False},'Preissue rain requires explicit development-only'),('adam_nonzero_decay','ffn_causal_forecast',{'optimizer':'adam','weight_decay':.1},'Forecast prototype requires')]:
        c=json.loads((a.templates/('native_'+f+'_rate_hold_v1.json')).read_text());c.update(changes);cfg=a.dispatch/(case+'.json');cfg.write_text(json.dumps(c,indent=2)+'\n');batch=a.dispatch/(case+'.batch');batch.write_text(f'{f} {cfg.name}\n')
        run=subprocess.run([str(a.binary),str(batch),str(a.output/case)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,env=dict(os.environ,OMP_NUM_THREADS='2',CUDA_VISIBLE_DEVICES=''),timeout=60);(a.output/(case+'.log')).write_text(run.stdout);assert run.returncode and expected in run.stdout,(case,run.returncode,run.stdout);results.append({'case':case,'exit_code':run.returncode,'expected':expected})
    (a.output/'completion.json').write_text(json.dumps({'status':'ALL_REJECTED_BEFORE_TRAINING','fits':0,'cases':results},indent=2)+'\n');print(results)
if __name__=='__main__':main()
