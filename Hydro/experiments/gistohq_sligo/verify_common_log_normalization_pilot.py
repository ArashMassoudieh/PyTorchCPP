#!/usr/bin/env python3
"""Independent raw-math/hash review plus reference-by-normalization interaction."""
import argparse,json,csv,math,zipfile
from inspect_forecast_head_bounds import ArchiveReader
from pathlib import Path
from verify_state_reference_pilot import review

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args();plan=json.loads((a.root/'screen_plan.json').read_text());assert len(plan['jobs'])==4
    result=review(a.root);result['scope']='Four seed42 fits, reused2017validation, normalization-by-reference factorial; zero test rows, not blind skill.'
    arms={}
    common_scales=[]
    for j,r in zip(plan['jobs'],result['results']):
        r['reference']=j['reference'];arms[j['family'],j['reference']]=r
        bundle=a.root/'fits'/j['name']/'bundles'/j['name']
        with zipfile.ZipFile(bundle/'models'/(j['family']+'.pt')) as archive:checkpoint=ArchiveReader(archive).load()
        qref=checkpoint.qref.values()[0]
        z=[math.log1p(float(row['observed'])/qref) for row in csv.DictReader((a.root/'support.csv').open()) if row['split']=='train']
        mean=math.fsum(z)/len(z);expected=math.sqrt(math.fsum((v-mean)**2 for v in z)/len(z));actual=checkpoint.training_log_scale.values()[0]
        assert math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-12),(actual,expected)
        common_scales.append(actual)
    assert max(common_scales)-min(common_scales)<1e-12
    result['independent_train_log_scales']=common_scales
    result['normalization_reference_interaction']={}
    for family in sorted({j['family'] for j in plan['jobs']}):
        legacy=arms[family,'legacy'];state=arms[family,'state'];d={}
        for metric in ['nse','r_squared','mae','high_flow_rmse']:
            old=state['control'][metric]-legacy['control'][metric];new=state['candidate'][metric]-legacy['candidate'][metric];d[metric]={'state_minus_legacy_old_loss':old,'state_minus_legacy_common_loss':new,'interaction':new-old}
        result['normalization_reference_interaction'][family]=d
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
