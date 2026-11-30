#!/usr/bin/env python3
"""Incremental native future-forcing perturbation, no gradients or calibration."""
import csv,json,subprocess,tempfile
from pathlib import Path
from run_urban_soil_calibration import sha,save

def main(root):
    p=json.loads((root/'plan.json').read_text())
    with tempfile.TemporaryDirectory(prefix='dual_clock_causality_') as temp:
        t=Path(temp);configs=[]
        for name,key in [('radar','train_config'),('background','background_train_config')]:
            d=t/name;d.mkdir();c=json.loads(Path(p[key]).read_text());mp=Path(c['hydrofusion_native_manifest_path']);m=json.loads(mp.read_text())
            with (mp.parent/m['interval_csv']).open() as f:
                reader=csv.DictReader(f);fields=reader.fieldnames;rows=list(reader)
            for i,z in enumerate(rows):
                if i>=2000:z['p_mm_h']=str(float(z['p_mm_h'])*2+1)
            with (d/'intervals.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)
            m['interval_csv']='intervals.csv';m['interval_csv_sha256']=sha(d/'intervals.csv');save(d/'manifest.json',m)
            c['hydrofusion_native_manifest_path']=str(d/'manifest.json');c['hydrofusion_native_manifest_sha256']=sha(d/'manifest.json');save(d/'config.json',c);configs.append(d/'config.json')
        z=subprocess.run([p['binary'],'fixed',str(configs[0]),'unused',str(t/'mutated.csv'),str(configs[1])],capture_output=True,text=True,timeout=60)
        assert z.returncode==0,z.stderr
        def predictions(path):return {int(r['target_x']):float(r['predicted']) for r in csv.DictReader(path.open())}
        baseline=predictions(root/'preflight/train.csv');mutated=predictions(t/'mutated.csv');assert baseline.keys()==mutated.keys()
        early=[x for x in baseline if x<=2000];late=[x for x in baseline if x>2000]
        assert early and all(baseline[x]==mutated[x] for x in early)
        changed=sum(baseline[x]!=mutated[x] for x in late);assert changed>0
        report=dict(status='PASS',earlier_predictions_byte_value_identical=len(early),later_predictions_changed=changed,native_stdout=z.stdout,source_sha=sha(Path(__file__)),plan_sha=sha(root/'plan.json'),new_parameter_fits=0,new_neural_fits=0)
        save(root/'native_future_causality.json',report);print(json.dumps(report))
if __name__=='__main__':
    import sys
    main(Path(sys.argv[1]))
