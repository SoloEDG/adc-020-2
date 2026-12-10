import math
from dataclasses import dataclass
@dataclass(frozen=True)
class Contribution:
    loss: float
    gradient: tuple
    mass: float
    identities: tuple

def evaluate(compiled, log_rates):
    j=len(log_rates); k=len(log_rates[0])
    if not j or not k or any(len(row)!=k for row in log_rates): raise ValueError('rate shape')
    rates=[[math.exp(x) for x in row] for row in log_rates]
    if any(not math.isfinite(x) or x<=0 for row in rates for x in row): raise ValueError('unrepresentable rates')
    terms=[]; parts=[[[] for _ in range(k)] for _ in range(j)]; masses=[]; ids=[]
    for o,exposure,event_bin in compiled:
        if len(exposure)!=j: raise ValueError('grid mismatch')
        hazard=math.fsum(exposure[b]*math.fsum(rates[b]) for b in range(j))
        terms.append(o.weight*(hazard-(log_rates[event_bin][o.cause-1] if o.cause else 0)))
        for b in range(j):
            for c in range(k):
                parts[b][c].append(o.weight*(exposure[b]*rates[b][c]-(1 if o.cause==c+1 and b==event_bin else 0)))
        masses.append(o.weight);ids.append(o.id)
    return Contribution(math.fsum(terms),tuple(tuple(math.fsum(x) for x in row) for row in parts),math.fsum(masses),tuple(ids))
