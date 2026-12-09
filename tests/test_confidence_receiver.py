"""Deterministic receive-during-inference contract; no network/GPU timing claims."""
import contextlib,queue,struct,threading,time,unittest,zlib
from unittest.mock import patch
import numpy as np
import confidence_loop as loop

class ReceiverContract(unittest.TestCase):
    def run_case(self,coalesce,target='predicted_class',first_probability=.5,stop_on_alarm=True):
        rgb=np.arange(256*256*3,dtype=np.uint8).reshape(256,256,3)
        tiles=rgb.reshape(16,16,16,16,3).transpose(0,2,1,3,4).reshape(256,16,16,3)
        pending=queue.Queue();source_ready=threading.Event();decoded=threading.Event()
        state=dict(frame=0,inputs=0,forward=0,received=0,reverse=0,stopped=0)
        def deliver(tile):
            b=tiles[tile].tobytes();h=loop.HEADER.pack(b'SEL1',state['frame'],1,tile,1,zlib.crc32(b),tile,2,0,768,0)
            state['forward']+=1;pending.put(h+b)
        class Socket:
            def __init__(self,*args):pass
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def bind(self,address):self.address=address
            def sendto(self,data,address):
                h=loop.HEADER.unpack_from(data)
                if h[7]==254:state['reverse']+=1;state['stopped']=1
                else:
                    state['inputs']+=1
                    if h[3]==0:deliver(0)
                    if state['inputs']==256:source_ready.set()
            def recvmsg(self,*args):
                try:b=pending.get_nowait()
                except queue.Empty:raise BlockingIOError
                state['received']+=1
                if state['received']==(11 if stop_on_alarm else 256):decoded.set()
                return b,[],0,('198.18.53.2',9030)
        rx=Socket()
        def select(read,*args):
            if not pending.empty():return [rx],[],[]
            time.sleep(.0001);return [],[],[]
        def control(node,magic=b'SEST',a=0,b=0,c=0):
            if magic==b'SEBG':state['frame']=a
            forward=state['forward'];reverse=state['reverse']
            return dict(model_id='0000000000000001',rate=100000,received=state['inputs'] if node==52 else forward,
                sent=forward,stopped=state['stopped'],inflight=0,failed=0,invalid=0,phy_missed=0,phy_errors=0,
                compute_ns=0,wire_bytes=886*forward if node==52 else 0,reverse_wire_bytes=118*reverse if node==53 else 0,
                phy_tx_packets=forward if node==52 else reverse,phy_rx_packets=reverse if node==52 else forward,
                phy_tx_bytes=862*forward if node==52 else 94*reverse)
        snapshots=[]
        def predict(x):
            snapshots.append(x.copy());assert source_ready.wait(1)
            if (coalesce or not stop_on_alarm) and len(snapshots)==1:
                for tile in range(1,11 if stop_on_alarm else 256):deliver(tile)
                assert decoded.wait(1)
                # The RX thread must finish installing its last decoded packet.
                time.sleep(.005)
                assert np.array_equal(x,snapshots[0]),'Inference snapshot changed during reception'
                return first_probability
            return .9 if stop_on_alarm else .01
        with patch.object(loop.fcntl,'flock',lambda *args:None),patch.object(loop,'control',control),patch.object(loop,'model_id',lambda _:1),patch.object(loop,'host_udp_errors',lambda:0),patch.object(loop,'receiver',lambda:contextlib.nullcontext(rx)),patch.object(loop.socket,'socket',Socket),patch.object(loop.select,'select',select):
            result,_=loop.exchange(rgb,None,0,100000,predict,target=target,stop_on_alarm=stop_on_alarm)
        self.assertEqual([h['tiles'] for h in result['history']],([1,11] if coalesce else [1]) if stop_on_alarm else [1,256])
        self.assertEqual(result['stop_reason'],('fire_confidence' if target=='fire' else 'confidence') if stop_on_alarm else 'full_without_early_stop')
        if not stop_on_alarm:
            self.assertEqual(result['first_alarm_ns'],result['history'][0]['decision_ns'])
            self.assertEqual(result['first_alarm_tiles'],1)
            self.assertFalse(result['threshold_reached'])
            self.assertEqual(result['received_tiles'],256)
        self.assertEqual(result['input_tiles'],256)
        for snapshot,h in zip(snapshots,result['history']):
            expected=np.zeros_like(tiles);expected[h['tile_ids']]=tiles[h['tile_ids']]
            expected=expected.reshape(16,16,16,16,3).transpose(0,2,1,3,4).reshape(256,256,3)
            self.assertTrue(np.array_equal(snapshot,expected))
        if coalesce:self.assertEqual(result['history'][0]['new_during_inference'],10)

    def test_first_tile_can_stop(self):self.run_case(False)
    def test_all_arrivals_during_inference_join_next_snapshot(self):self.run_case(True)
    def test_strict_threshold(self):
        for p in (.8,.2,.5):self.assertFalse(loop.exceeds_threshold(p))
        for p in (.801,.199):self.assertTrue(loop.exceeds_threshold(p))

    def test_fire_target_ignores_high_nonfire_confidence(self):self.run_case(True,'fire',.01)
    def test_first_tile_fire_can_stop(self):self.run_case(False,'fire')
    def test_alarm_latched_but_no_stop_ablation_delivers_all(self):self.run_case(False,'fire',.9,False)
    def test_fire_threshold_boundary(self):
        for p in (0,.01,.2,.5,.8):self.assertFalse(loop.exceeds_threshold(p,target='fire'))
        for p in (.80001,.9,1):self.assertTrue(loop.exceeds_threshold(p,target='fire'))

if __name__=='__main__':unittest.main()
