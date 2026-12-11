import tempfile,time,unittest
from pathlib import Path
from monitor_ipc import atomic_json,consume_ack,read_json
from system_v04 import EventManager
class AckTests(unittest.TestCase):
    def test_ack_guards(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);events=[];m=EventManager(events.append);m.update(1,"FALL",True)
            eid=m.id
            for i,state,target,age,expected in [
                (1,"FALL",eid,0,"blocked_fall"),(2,"NORMAL","wrong",0,"event_changed"),
                (3,"NORMAL",eid,20,"expired"),(4,"NORMAL",eid,0,"acknowledged")]:
                self.assertTrue(atomic_json(out/"ack_request.json",dict(request_id=str(i),session=out.name,event_id=target,created_at=time.time()-age)))
                consume_ack(out,m,state,2,lambda t:None)
                self.assertEqual(read_json(out/"ack_result.json")["status"],expected)
                self.assertEqual(m.id is None,i==4)
            self.assertEqual(events[-1]["event"],"ALARM_ACK")
            consume_ack(out,m,"NORMAL",3,lambda t:None)
            self.assertEqual(len(events),2)
if __name__=="__main__":unittest.main()
