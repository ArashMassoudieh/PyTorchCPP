#!/usr/bin/env bash
# Full-stage input preparation (cutoff 77014 = last validation target x; validateSplitCutoffs forbids 77015, arms train2015_2018 / train2015_2020). Mirrors the s2 recipe; no fits, no observed-Q beyond the seal.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
B="/home/arash/Dropbox/HydroPINN paper/data";S="$B/hydrofusion_multi_year_2023_inputs_full";A="$B/mrms_preissue_rate_2019_2023_audit_upto77015_20261204"
W=/mnt/3rd900/Projects/PyTorchCPP/build-hf-state-reference-20261128/full2023prep;BIN=/tmp/multiyear2023_bins;mkdir -p "$W"
python3 build_multi_year_2023_inputs.py "$A" "$S" --cutoff 77014 --prefix 35064 --prefix 52608 | tail -6
python3 - <<'PY'
import json,hashlib
B="/home/arash/Dropbox/HydroPINN paper/data";S=B+"/hydrofusion_multi_year_2023_inputs_full";W="/mnt/3rd900/Projects/PyTorchCPP/build-hf-state-reference-20261128/full2023prep"
sha=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest();m=S+'/main_end77014/native_input_manifest.json'
for arm,end in [('train2015_2018',35064),('train2015_2020',52608)]:
    c=json.load(open('/home/arash/Dropbox/HydroPINN paper/results/hydrofusion_full_year_train2015_eval2016_20261129/configs/train2015_eval2016_ffn_physical_forecast_s42.json'))
    c.update(experiment_id='full_prep_'+arm,train_end_x=end,validation_end_x=77014,test_end_x=77015,hydrofusion_native_manifest_path=m,hydrofusion_native_manifest_sha256=sha(m),hydrofusion_preissue_rain_path=S+'/preissue_rain.csv',hydrofusion_preissue_rain_sha256=sha(S+'/preissue_rain.csv'),hydrofusion_preissue_rain_provenance_sha256=sha(S+'/preissue_rain_provenance.json'))
    json.dump(c,open(f'{W}/prep_{arm}.json','w'),indent=1)
PY
cd "$W";for arm in train2015_2018 train2015_2020;do "$BIN/multi_year_2023_feature_preflight" prep_$arm.json "$S/support_${arm}_full.csv" 2>&1|tail -2;done
python3 - "$S" <<'PY'
import csv,sys,collections
S=sys.argv[1]
for arm in ['train2015_2018','train2015_2020']:
    rows=list(csv.DictReader(open(f'{S}/support_{arm}_full.csv')))
    with open(f'{S}/support_{arm}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['split','target_x','observed']);w.writerows([[r['split'],r['target_x'],r['observed']] for r in rows])
    print(arm,collections.Counter(r['split'] for r in rows),'x range',min(int(r['target_x']) for r in rows),max(int(r['target_x']) for r in rows))
PY
cd /mnt/3rd900/Projects/PyTorchCPP/Hydro/experiments/gistohq_sligo
python3 - <<'PY'
import json,csv
from prepare_hydrofusion_search_slice import prepare
B="/home/arash/Dropbox/HydroPINN paper/data";S=B+"/hydrofusion_multi_year_2023_inputs_full"
base=json.load(open(B+'/hydrofusion_multi_year_2023_inputs_s1_eval2019/calib_config_train2015_2018.json'))
for arm,end in [('train2015_2018',35064),('train2015_2020',52608)]:
    prepare(B+'/hydrofusion_radar_matched_2015_2023_20261201/radar1_candidate/native_input_manifest.json',f'{S}/native_{arm}_end{end}',end)
    c=dict(base,experiment_id='calib_'+arm,train_end_x=end,hydrofusion_native_manifest_path=f'{S}/native_{arm}_end{end}/native_input_manifest.json')
    json.dump(c,open(f'{S}/calib_config_{arm}.json','w'),indent=1)
    rows=[r for r in csv.DictReader(open(f'{S}/support_{arm}.csv')) if r['split']=='train']
    with open(f'{S}/train_support_{arm}.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['target_x','observed']);w.writerows([[r['target_x'],r['observed']] for r in rows])
    print(arm,'train rows',len(rows));assert len(rows)=={'train2015_2018':26887,'train2015_2020':39798}[arm]
PY
cd "$W";for t in "train2015_2018 35064 26887" "train2015_2020 52608 39798";do set -- $t
 for k in 1 2;do o="$S/physical_TRAIN_selected_$1.json";[ $k = 2 ]&&o="$S/physical_TRAIN_selected_$1_run2.json";"$BIN/calibrate_multi_year_2023_physical" "$S/calib_config_$1.json" "$S/native_$1_end$2/native_input_manifest.json" "$S/preissue_rain_prefix_$2.csv" "$S/train_support_$1.csv" "$o" $3 2>&1|tail -1;done
 cmp "$S/physical_TRAIN_selected_$1.json" "$S/physical_TRAIN_selected_$1_run2.json" && echo "$1 calibration runs identical";done
echo PREP_DONE
