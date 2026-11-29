#!/usr/bin/env python3
"""Read-only restricted archive inspection. Bound standardized LSTM residual head,
not total Q and not a proof that training attains the bound. No torch dependency.
"""
import collections,io,pickle,struct,zipfile,math,json,csv,argparse,hashlib
from pathlib import Path
class Record:
    def __setstate__(self,state):self.__dict__.update(state)
class Tensor:
    def __init__(self,storage,offset,shape,stride,*args):self.storage,self.offset,self.shape,self.stride=storage,offset,shape,stride
    def values(self):
        fmt,raw=self.storage;size=struct.calcsize(fmt)
        import itertools
        return [struct.unpack_from('<'+fmt,raw,size*(self.offset+sum(i*s for i,s in zip(index,self.stride))))[0] for index in itertools.product(*(range(n) for n in self.shape))]
class ArchiveReader(pickle.Unpickler):
    def __init__(self,z):super().__init__(io.BytesIO(z.read('archive/data.pkl')));self.z=z
    def find_class(self,module,name):
        if module.startswith('__torch__') and name=='Module':return Record
        if module=='torch._utils' and name=='_rebuild_tensor_v2':return Tensor
        if module=='torch' and name in ['FloatStorage','DoubleStorage']:return 'f' if name=='FloatStorage' else 'd'
        if module=='collections' and name=='OrderedDict':return collections.OrderedDict
        raise ValueError('Unsupported archive global '+module+'.'+name)
    def persistent_load(self,pid):
        tag,dtype,key,device,count=pid
        if tag!='storage' or device!='cpu':raise ValueError('Unsupported storage')
        raw=self.z.read('archive/data/'+key)
        if len(raw)!=struct.calcsize(dtype)*count:raise ValueError('Storage size mismatch')
        return dtype,raw

def inspect(bundle,train_csv):
    config=json.loads((bundle/'experiment_config.json').read_text());models=list(csv.DictReader((bundle/'models.csv').open()));assert len(models)==1
    model=bundle/models[0]['file'];assert hashlib.sha256(model.read_bytes()).hexdigest()==models[0]['sha256']
    assert models[0]['approach']=='lstm_physical_forecast','LSTM bound only'
    with zipfile.ZipFile(model) as z:root=ArchiveReader(z).load()
    fc=root.weights.lstm.fc;w=fc.weight.values();b=fc.bias.values();assert len(b)==1 and all(math.isfinite(x) for x in w+b)
    lo=b[0]-math.fsum(abs(x) for x in w);hi=b[0]+math.fsum(abs(x) for x in w)
    scaler=[z for z in csv.DictReader((bundle/'scalers.csv').open()) if z['kind']=='target'];assert len(scaler)==1
    offset=float(scaler[0]['offset']);scale=float(scaler[0]['scale']);assert scale>0
    low=offset+scale*lo;high=offset+scale*hi
    values=[];required=[];prev=-1
    for row in csv.DictReader(train_csv.open()):
        x=float(row['target_x']);assert math.isfinite(x) and x.is_integer() and prev<x<=config['train_end_x']<77016;prev=x
        values.append(float(row['learned_log_delta']));required.append(float(row['required_log_delta']))
    assert values and all(math.isfinite(x) for x in values+required)
    assert min(values)>=low-1e-5 and max(values)<=high+1e-5,'Measured predictions violate calculated bound'
    return {'head_hidden_units':len(w),'standardized_residual_bounds':[lo,hi],'log_residual_bounds':[low,high],'train_predicted_log_residual_range':[min(values),max(values)],'train_required_log_residual_range':[min(required),max(required)],'required_train_rows_outside_bounds':sum(x<low or x>high for x in required),'n':len(values),'model_sha256':models[0]['sha256'],'limitation':'Loose mathematical hidden-state bound, no attainable-skill claim; physical Q bound varies with origin reference and inverse log transform. TRAIN only.'}
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('bundle',type=Path);ap.add_argument('csv',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args()
    with a.output.open('x') as f:json.dump(inspect(a.bundle,a.csv),f,indent=2,allow_nan=False)
