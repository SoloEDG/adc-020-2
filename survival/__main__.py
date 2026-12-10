import argparse,json,math
from .observations import Cohort
from .stream import RecordStream
from .timeline import Grid
from .training import State,train_step
from .prediction import predict
from .diagnostics import exposure_report
from .checkpoint import save,load

def main():
    p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('--ends',default='1,2,4,8');p.add_argument('--causes',type=int,default=2);p.add_argument('--workers',type=int,default=1);p.add_argument('--steps',type=int,default=3);p.add_argument('--checkpoint');a=p.parse_args()
    cohort=Cohort(a.causes);stream=RecordStream(cohort)
    with open(a.input,'rb') as f:
        for block in iter(lambda:f.read(8192),b''):stream.feed(block)
    stream.finish();grid=Grid(tuple(map(float,a.ends.split(',')))); rows=cohort.snapshot()
    state=State(tuple((math.log(0.1),)*a.causes for _ in grid.ends),tuple((0.0,)*a.causes for _ in grid.ends))
    history=[]
    for _ in range(a.steps):state,r=train_step(state,grid,rows,a.workers);history.append(r)
    if a.checkpoint:
        save(a.checkpoint,state,grid);restored,g=load(a.checkpoint)
        if restored!=state or g!=grid:raise RuntimeError('checkpoint mismatch')
    print(json.dumps(dict(history=history,prediction=predict(state,grid,0,grid.ends[-1]),diagnostics=exposure_report(grid,rows,a.causes)),allow_nan=False))
if __name__=='__main__':main()
