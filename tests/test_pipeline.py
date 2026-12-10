import unittest,math,json,tempfile,os,random
from survival.observations import Observation,Cohort
from survival.stream import RecordStream
from survival.timeline import Grid
from survival.objective import evaluate
from survival.training import State,train_step
from survival.prediction import predict
from survival.diagnostics import exposure_report
from survival.checkpoint import save,load
class Pipeline(unittest.TestCase):
    def setUp(self):
        self.g=Grid((1.,3.,8.));self.s=State(((math.log(.2),math.log(.3)),)*3,((0.,0.),)*3)
        self.rows=(Observation('x',.5,2,1),Observation('y',1,5,0,2),Observation('z',0,3,2))
    def test_analytic_likelihood(self):
        r=evaluate(self.g.compile(self.rows),self.s.log_rates)
        self.assertAlmostEqual(r.loss,.5*(1.5+8+3)-math.log(.2)-math.log(.3))
    def test_gradient_difference(self):
        r=evaluate(self.g.compile(self.rows),self.s.log_rates);h=1e-5
        for b in range(3):
            for c in range(2):
                m=[list(x) for x in self.s.log_rates];m[b][c]+=h
                plus=evaluate(self.g.compile(self.rows),m).loss;m[b][c]-=2*h
                minus=evaluate(self.g.compile(self.rows),m).loss
                self.assertAlmostEqual((plus-minus)/(2*h),r.gradient[b][c],places=8)
    def test_joint_incidence(self):
        p=predict(self.s,self.g,.5,5)
        self.assertAlmostEqual(p['survival'],math.exp(-.5*4.5))
        self.assertAlmostEqual(p['incidence'][0],.4*(1-p['survival']))
        self.assertAlmostEqual(sum(p['incidence'])+p['survival'],1)
    def test_tiny_mass(self):
        s=State(((-40.,-40.),)*3,((0.,0.),)*3)
        p=predict(s,self.g,0,1)
        self.assertGreater(p['incidence'][0],0)
    def test_parallel_equivalence(self):
        a,ra=train_step(self.s,self.g,self.rows,1)
        b,rb=train_step(self.s,self.g,self.rows,4)
        self.assertEqual(a,b);self.assertEqual(ra,rb)
    def test_stream_cuts_and_truncation(self):
        raw=(json.dumps(dict(id='中文',entry=.1,exit=2,cause=1),ensure_ascii=False)+'\n').encode()
        for cut in range(len(raw)+1):
            c=Cohort(2);p=RecordStream(c);p.feed(raw[:cut]);p.feed(b'');p.feed(raw[cut:]);p.finish();self.assertEqual(c.snapshot()[0].id,'中文')
        c=Cohort(2);p=RecordStream(c);p.feed(raw[:-1])
        with self.assertRaises(ValueError):p.finish()
        self.assertEqual(c.snapshot(),())
    def test_cohort_atomic_conflict(self):
        c=Cohort(2);x=dict(id='x',entry=0,exit=1,cause=0);c.publish([x])
        with self.assertRaises(ValueError):c.publish([dict(x,id='new'),dict(x,cause=1)])
        self.assertEqual(len(c.snapshot()),1)
    def test_diagnostics(self):
        r=exposure_report(self.g,self.rows,2)
        self.assertEqual(r['exposure'],[1.5,7.,4.]);self.assertEqual(r['events'],[[0.,0.],[1.,1.],[0.,0.]])
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=os.path.join(d,'model.json');save(p,self.s,self.g);self.assertEqual(load(p),(self.s,self.g))
            with open(p) as f:x=json.load(f)
            x['payload']['step']=2
            with open(p,'w') as f:json.dump(x,f)
            with self.assertRaises(ValueError):load(p)
    def test_reject_invalid(self):
        for x in [dict(id='x',entry=0,exit=1,cause=True),dict(id='x',entry=1,exit=0,cause=1),dict(id='x',entry=0,exit=float('nan'),cause=1)]:
            with self.assertRaises(ValueError):Observation.parse(x,2)

    def test_deep_state_ownership(self):
        a=[[-2.]];b=[[0.]];s=State(a,b);g0=[1.];g=Grid(g0)
        a[0][0]=float('nan');b[0][0]=1;g0[0]=-1
        self.assertEqual(s.log_rates,((-2.,),));self.assertEqual(s.velocity,((0.,),));self.assertEqual(g.ends,(1.,))
    def test_cross_model_shape(self):
        g=Grid((1.,))
        with self.assertRaises(ValueError):predict(self.s,g,0,1)
        with self.assertRaises(ValueError):train_step(self.s,g,self.rows)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):save(os.path.join(d,'x'),self.s,g)
    def test_random_parallel_tolerance(self):
        r=random.Random(17)
        rows=tuple(Observation(str(i),r.random(),1+r.random()*6,i%3,.1+r.random()*3) for i in range(200))
        a,ra=train_step(self.s,self.g,rows,1);b,rb=train_step(self.s,self.g,rows,3)
        for aa,bb in zip(a.log_rates+a.velocity,b.log_rates+b.velocity):
            for x,y in zip(aa,bb):self.assertLessEqual(abs(x-y),1e-13)
        self.assertLessEqual(abs(ra['loss']-rb['loss']),1e-13)
