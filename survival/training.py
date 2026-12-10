import math, json, hashlib
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
from .objective import evaluate
@dataclass(frozen=True)
class State:
    log_rates: tuple
    velocity: tuple
    step: int=0
    def __post_init__(self):
        object.__setattr__(self,'log_rates',tuple(tuple(r) for r in self.log_rates))
        object.__setattr__(self,'velocity',tuple(tuple(r) for r in self.velocity))
        if not self.log_rates or not self.log_rates[0] or len(self.log_rates)!=len(self.velocity): raise ValueError('state shape')
        k=len(self.log_rates[0])
        if any(len(r)!=k for r in self.log_rates+self.velocity): raise ValueError('state shape')
        if type(self.step) is not int or self.step < 0: raise ValueError('step')
        if any(not math.isfinite(v) for r in self.log_rates+self.velocity for v in r): raise ValueError('finite state')
    @property
    def fingerprint(self):
        return hashlib.sha256(json.dumps([self.log_rates,self.velocity,self.step],separators=(',',':')).encode()).hexdigest()

def train_step(state, grid, observations, workers=1, lr=0.01, momentum=0.8):
    if len(state.log_rates)!=len(grid.ends): raise ValueError('model/grid shape')
    if workers<1 or lr<=0 or not math.isfinite(lr) or not 0<=momentum<1: raise ValueError('optimizer configuration')
    if len({o.id for o in observations})!=len(observations): raise ValueError('duplicate subjects')
    compiled=grid.compile(observations)
    chunks=[compiled[i::workers] for i in range(workers)]
    if workers==1: results=[evaluate(chunks[0],state.log_rates)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results=list(pool.map(evaluate,chunks,[state.log_rates]*workers))
    mass=math.fsum(r.mass for r in results)
    if mass<=0: raise ValueError('empty training cohort')
    j=len(state.log_rates); k=len(state.log_rates[0])
    grad=tuple(tuple(math.fsum(r.gradient[b][c] for r in results)/mass for c in range(k)) for b in range(j))
    velocity=tuple(tuple(momentum*state.velocity[b][c]+grad[b][c] for c in range(k)) for b in range(j))
    rates=tuple(tuple(state.log_rates[b][c]-lr*velocity[b][c] for c in range(k)) for b in range(j))
    new=State(rates,velocity,state.step+1)
    return new,dict(loss=math.fsum(r.loss for r in results)/mass,mass=mass,subjects=sum(len(r.identities) for r in results),source=state.fingerprint)
