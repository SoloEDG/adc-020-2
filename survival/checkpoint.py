import json, hashlib, os, tempfile
from .training import State
from .timeline import Grid

def save(path,state,grid):
    if len(state.log_rates)!=len(grid.ends): raise ValueError('model/grid shape')
    payload=dict(version=1,ends=grid.ends,log_rates=state.log_rates,velocity=state.velocity,step=state.step)
    canonical=json.dumps(payload,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    envelope=dict(payload=payload,sha256=hashlib.sha256(canonical).hexdigest())
    folder=os.path.dirname(os.path.abspath(path))
    fd,tmp=tempfile.mkstemp(dir=folder,prefix='.checkpoint-')
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(envelope,f,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def load(path):
    with open(path) as f: envelope=json.load(f)
    p=envelope['payload']
    canonical=json.dumps(p,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if hashlib.sha256(canonical).hexdigest()!=envelope['sha256'] or p['version']!=1: raise ValueError('checkpoint integrity/version')
    state=State(tuple(map(tuple,p['log_rates'])),tuple(map(tuple,p['velocity'])),p['step']);grid=Grid(tuple(p['ends']))
    if len(state.log_rates)!=len(grid.ends): raise ValueError('model/grid shape')
    return state,grid
