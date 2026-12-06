#!/usr/bin/env python3
"""Join the audited 2015-2018 hourly basin radar CSV with the 2019-2023-10-14 extension (same producer script logic,
same weights) into one 77,015-row CSV + receipt for the extended matched-package preparer. Weather only; no Q.
The old rows are carried byte-for-byte; the extension's last row (interval ending at the sealed boundary) is dropped."""
import csv,datetime,hashlib,json,sys
from pathlib import Path
BASE=Path('/home/arash/Dropbox/HydroPINN paper')
OLD=BASE/'audits/hydrofusion_causal_storm_inputs_20261120/basin_radar_2015_2018'
NEW=BASE/'data/hydrofusion_radar_basin_2019_2023_20261201'
OUT=Path(sys.argv[1]);ROWS=77015;EPOCH=1420070400
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ob=(OLD/'basin_rainfall.csv').read_bytes();nb=(NEW/'basin_rainfall.csv').read_bytes();old=ob.decode().splitlines(keepends=True);new=nb.decode().splitlines(keepends=True)
 head='interval_start_epoch,valid_end_epoch,spatial_coverage,rainfall_valid,p_mm_h'
 assert old[0].rstrip('\r\n')==new[0].rstrip('\r\n')==head and old[0][len(head):]==new[0][len(head):]
 body=old[1:]+new[1:ROWS-len(old[1:])+1];assert len(body)==ROWS and all(l.endswith(old[0][len(head):]) for l in body)
 for i,l in enumerate(body):
  f=l.split(',');assert int(f[0])==EPOCH+3600*i and int(f[1])==EPOCH+3600*(i+1),i
 OUT.mkdir(parents=True,exist_ok=False);(OUT/'basin_rainfall.csv').write_bytes(''.join([old[0]]+body).encode())
 assert (OUT/'basin_rainfall.csv').read_bytes().startswith(ob)
 body=[l.rstrip('\r\n') for l in body]
 cov={}
 for i,l in enumerate(body):
  f=l.split(',');y=str(datetime.datetime.fromtimestamp(int(f[0]),datetime.timezone.utc).year);c=cov.setdefault(y,dict(rows=0,valid_hours=0,missing_hours=0));c['rows']+=1;c['valid_hours']+=int(f[3]);c['missing_hours']+=1-int(f[3])
 rec=dict(schema='HydroFusionExtendedBasinRadar-v1',csv_sha256=sha(OUT/'basin_rainfall.csv'),rows=ROWS,annual_coverage=cov,
  parts=dict(old_csv_sha256=sha(OLD/'basin_rainfall.csv'),old_receipt_sha256=sha(OLD/'receipt.json'),extension_csv_sha256=sha(NEW/'basin_rainfall.csv'),extension_receipt_sha256=sha(NEW/'receipt.json'),
  weights_sha256=json.loads((NEW/'receipt.json').read_text())['plan']['weights_sha256']),
  note='Old 35,064 rows byte-identical prefix; extension rows end at interval index 77014 (valid end 2023-10-14T23:00Z); the extension row ending at the sealed boundary is dropped.',
  release_policy='assumed_fixed_hourly_delay_1h_not_historical_operational_certification',status='EXTRACTED_NOT_RESEARCH_INPUT_ACCEPTED')
 assert rec['parts']['weights_sha256']==json.loads((OLD/'receipt.json').read_text())['plan']['weights_sha256']
 (OUT/'receipt.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(cov))
if __name__=='__main__':main()
