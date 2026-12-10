import math

def predict(state, grid, start, stop):
    """Joint probabilities conditional on no event at start."""
    if len(state.log_rates)!=len(grid.ends): raise ValueError('model/grid shape')
    duration=grid.duration(start,stop)
    k=len(state.log_rates[0]); cumulative=[0.0]*k; survival=1.0
    for b,dt in enumerate(duration):
        rates=[math.exp(x) for x in state.log_rates[b]]
        total=math.fsum(rates)
        if not math.isfinite(total) or total<=0: raise ValueError('unrepresentable rates')
        event_mass=survival*(-math.expm1(-total*dt))
        for c in range(k): cumulative[c]+=event_mass*(rates[c]/total)
        survival*=math.exp(-total*dt)
    return dict(survival=survival,incidence=cumulative,model=state.fingerprint,start=start,stop=stop)
