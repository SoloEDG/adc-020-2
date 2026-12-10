import sys,os,time,math,json,statistics,random,tracemalloc,platform
sys.path.insert(0,os.path.dirname(os.path.dirname(__file__)))
from survival.observations import Observation
from survival.timeline import Grid
from survival.training import State,train_step
from survival.prediction import predict
r=random.Random(17);g=Grid(tuple(float(i) for i in range(1,33)))
rows=tuple(Observation(str(i),r.random()*8,9+r.random()*22,i%4) for i in range(2000))
s=State(((-3.,-4.,-5.),)*32,((0.,0.,0.),)*32)
times=[]
for rep in range(6):
 t=time.perf_counter();out,report=train_step(s,g,rows);dt=time.perf_counter()-t
 if rep:times.append(dt)
tracemalloc.start();out,report=train_step(s,g,rows);current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
print(json.dumps(dict(python=sys.version,platform=platform.platform(),seed=17,subjects=2000,bins=32,causes=3,seconds=times,median=statistics.median(times),python_peak_bytes=peak,loss=report['loss'],probability_mass=sum(predict(out,g,0,32)['incidence'])+predict(out,g,0,32)['survival'])))
