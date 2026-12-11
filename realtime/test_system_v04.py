"""Run without PyTorch/YOLO: python test_system_v04.py [--samples path]"""
import argparse, csv, unittest
from system_v04 import Scheduler, EventManager, TargetSelector, atomic_json
from pathlib import Path
from unittest.mock import patch
import tempfile, json

class Tests(unittest.TestCase):
    def test_latch(self):
        log=[]; m=EventManager(log.append)
        m.update(1,'FALL',True,1,.9)
        first=m.id
        m.update(2,'UNKNOWN',False)
        m.update(3,'NORMAL',False)
        self.assertEqual(m.id,first)
        m.update(4,'FALL',True,3,.9)
        self.assertEqual(m.id,first)
        self.assertEqual(m.triggers,2)
        self.assertEqual(m.count,1)
        m.finish(5)
        self.assertEqual(m.id,first)
        m.acknowledge(6)
        self.assertIsNone(m.id)
        m.update(7,'FALL',True,3,.9)
        self.assertNotEqual(m.id,first)
        self.assertEqual(m.count,2)
    def test_grid(self):
        s=Scheduler(mode="grid")
        self.assertEqual(sum(s.due(i/30) for i in range(300)),100)
    def test_gap(self):
        s=Scheduler(mode="grid")
        self.assertTrue(s.due(0))
        self.assertTrue(s.due(.41))
        self.assertEqual(s.skipped,3)
        self.assertFalse(s.due(.42))
    def test_legacy(self):
        s=Scheduler(mode='legacy')
        self.assertTrue(s.due(.02))
        self.assertFalse(s.due(.1))
        self.assertTrue(s.due(.12))
    def test_default_compatible(self):
        s=Scheduler()
        ts=[i/30 + (i%3)*.001 for i in range(300)]
        accepted=[t for t in ts if s.due(t)]
        self.assertEqual(s.mode,'legacy')
        self.assertTrue(all(b-a>=.1-1.01e-6 for a,b in zip(accepted,accepted[1:])))
    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"state.json"
            self.assertTrue(atomic_json(p,{"x":1}))
            with patch.object(Path,"replace",side_effect=PermissionError("locked")):
                self.assertFalse(atomic_json(p,{"x":2}))
            self.assertEqual(json.loads(p.read_text()),{"x":1})
            self.assertEqual(list(Path(d).glob("*.tmp")),[])
            self.assertTrue(atomic_json(p,{"x":3}))
            self.assertEqual(json.loads(p.read_text()),{"x":3})
    def test_tracking(self):
        s=TargetSelector()
        a=(1,[0,0,100,200],[]); b=(2,[400,0,450,100],[])
        c=(3,[0,80,180,170],[])
        self.assertEqual(s.select(0,[a,b],(480,640))[0],[a])
        self.assertEqual(s.select(.1,[b,a],(480,640))[0],[a])
        self.assertEqual(s.select(.2,[b],(480,640))[0],[])
        self.assertEqual(s.select(.7,[b,c],(480,640))[0],[c])
        self.assertEqual(s.select(2.4,[b],(480,640))[0],[b])
    def test_roi(self):
        s=TargetSelector([0,0,.5,1])
        a=(1,[0,0,100,200],[]); b=(2,[400,0,600,300],[])
        self.assertEqual(s.select(0,[a,b],(480,640))[0],[a])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--samples')
    args=ap.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():raise SystemExit(1)
    if args.samples:
        with open(args.samples,encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        log=[];m=EventManager(log.append)
        expected=sum(int(r['new_alarm']) for r in rows)
        for r in rows:m.update(float(r['time_sec']),r['state'],bool(int(r['new_alarm'])),r.get('track_id'),r.get('score'))
        assert m.triggers==expected
        assert (m.id is not None)==bool(expected)
        print('Replay PASS:',len(rows),'samples;',expected,'raw alarms;',m.count,'unacknowledged incident(s)')
