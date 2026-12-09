"""Dual-task asynchronous v2 receiver. HOL releases only contiguous ranks."""
import hashlib,json,math,socket,threading,time
from pathlib import Path
import numpy as np
from tilenic_stage2_wire import DATA,STOP,END,END_ACK,EXPIRED,decode,encode,END_BODY,require

class Stage2Receiver:
    def __init__(self,cases,images,predict,bind,relay,drop_first_end=False,drop_first_end_ack=False):
        self.cases={c['frame']:c for c in cases};self.images=images;self.predict=predict;self.relay=relay
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);self.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4*1024*1024);self.sock.bind(bind);self.sock.settimeout(.05)
        self.cv=threading.Condition();self.stop=False;self.errors=[];self.threads=[];self.discard_end=drop_first_end;self.discard_ack=drop_first_end_ack
        self.states={f:dict(case=c,canvas=np.zeros((256,256,3),np.uint8),mask=np.zeros((256,256),np.float32),ranks={},tile_ranks={},base=0,arrivals=[],deliveries=[],history=[],evaluated=-1,version=0,alarm=False,end_body=None,closed=False,stop_sent_ns=None) for f,c in self.cases.items()}
    def start(self):
        for function in (self.receive,self.infer):
            thread=threading.Thread(target=self.guard,args=(function,),daemon=True);thread.start();self.threads.append(thread)
        return self
    def guard(self,function):
        try:function()
        except Exception as exc:
            with self.cv:self.errors.append(repr(exc));self.stop=True;self.cv.notify_all()
    def accept(self,raw,now):
        h,payload=decode(raw);require(h['frame'] in self.states,'unknown receiver frame');s=self.states[h['frame']];c=s['case']
        require(all(h[k]==c[k] for k in ('run','session','frame','task','episode')) and h['flags']&3==c['mode'] and bool(h['flags']&8)==bool(c.get('host',0)),'receiver case identity')
        if h['kind']==DATA:
            rank,tile=h['rank'],h['tile'];y,x=divmod(tile,16);expected=self.images[c['image']][y*16:y*16+16,x*16:x*16+16].tobytes();require(payload==expected,'received pixel mismatch')
            require(tile not in s['tile_ranks'] or s['tile_ranks'][tile]==rank,'tile mapped to multiple ranks')
            if rank in s['ranks']:
                require(s['ranks'][rank][0]==tile and s['ranks'][rank][1]==payload,'duplicate rank content differs');return
            require(not s['closed'],'new unseen DATA after terminal END_ACK');s['tile_ranks'][tile]=rank;s['ranks'][rank]=(tile,payload);s['arrivals'].append(dict(tile=tile,rank=rank,attempt=h['attempt'],ns=now,sha256=hashlib.sha256(payload).hexdigest()))
            release=[]
            if c['mode']==2:
                while s['base'] in s['ranks']:release.append(s['base']);s['base']+=1
            else:release=[rank]
            for index in release:
                delivered,body=s['ranks'][index];y,x=divmod(delivered,16);s['canvas'][y*16:y*16+16,x*16:x*16+16]=np.frombuffer(body,np.uint8).reshape(16,16,3);s['mask'][y*16:y*16+16,x*16:x*16+16]=1
                s['deliveries'].append(dict(tile=delivered,rank=index,ns=now));s['version']+=1
        elif h['kind'] in (END,EXPIRED):
            if self.discard_end:self.discard_end=False;return
            transmitted,attempts,ranks,reason=END_BODY.unpack(payload);require(ranks==h['rank'] and ranks<=256 and reason in (0,1,2),'END accounting')
            for arrival in s['arrivals']:require(arrival['rank']<ranks and transmitted[arrival['tile']//8]&(1<<(arrival['tile']%8)),'arrival absent from sender END bitmap')
            if s['end_body'] is not None:require(s['end_body']==payload,'END retry changed body')
            s['end_body']=payload;s['end_header']=h;s['end_ns']=now;s['end_reason']=reason;s['transmitted_ranks']=ranks;s['attempts']=attempts
            if c.get('full',False) and s['version']<256 and not s['closed']:
                s['closed']=True;s['incomplete_full_frame']=True;self.send_end_ack(s)
            elif s['closed']:self.send_end_ack(s)
            elif s['evaluated']==s['version'] and s['history']:s['closed']=True;self.send_end_ack(s)
        else:raise ValueError('receiver unexpected kind')
    def send_end_ack(self,s):
        if self.discard_ack:self.discard_ack=False;return
        self.sock.sendto(encode(dict(s['end_header'],kind=END_ACK),s['end_body']),self.relay);s['end_ack_ns']=time.monotonic_ns()
    def receive(self):
        while not self.stop:
            try:raw,peer=self.sock.recvfrom(2048)
            except socket.timeout:continue
            require(peer==self.relay,'receiver unexpected peer')
            with self.cv:self.accept(raw,time.monotonic_ns());self.cv.notify_all()
    def candidate(self):
        for s in self.states.values():
            if s['closed'] or s['alarm']:continue
            full=s['case'].get('full',False)
            if full and s['version']<256 and s['end_body'] is None:continue
            if s['version']>s['evaluated'] and (s['version'] or s['end_body'] is not None):return s
        return None
    def infer(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.stop or self.candidate() is not None or any(s['end_body'] is not None and s['alarm'] and not s['closed'] for s in self.states.values()))
                if self.stop:return
                for s in self.states.values():
                    if s['end_body'] is not None and s['alarm'] and not s['closed']:s['closed']=True;self.send_end_ack(s)
                s=self.candidate()
                if s is None:continue
                rgb=s['canvas'].copy();mask=s['mask'].copy();version=s['version'];ids=[d['tile'] for d in s['deliveries']];snapshot_ns=time.monotonic_ns()
            channels=rgb.transpose(2,0,1).astype(np.float32)/255
            if s['case']['task']==2:channels=np.concatenate((channels,mask[None]),axis=0)
            started=time.monotonic_ns();probability=float(self.predict(channels,s['case']));finished=time.monotonic_ns();require(math.isfinite(probability) and 0<=probability<=1,'invalid probability')
            with self.cv:
                s['history'].append(dict(tile_ids=ids,channels=channels.shape[0],canvas_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),snapshot_ns=snapshot_ns,started_ns=started,finished_ns=finished,probability=probability));s['evaluated']=version
                if probability>.8 and not s['alarm']:
                    s['alarm']=True;s['warning_ns']=finished;h=s.get('end_header')
                    if h is None:
                        from tilenic_stage2_wire import header
                        h=header(s['case'],STOP)
                    self.sock.sendto(encode(dict(h,kind=STOP),b''),self.relay);s['stop_sent_ns']=time.monotonic_ns()
                if s['end_body'] is not None and (s['alarm'] or s['evaluated']==s['version']):s['closed']=True;self.send_end_ack(s)
    def close(self):
        with self.cv:self.stop=True;self.cv.notify_all()
        for thread in self.threads:thread.join(3);require(not thread.is_alive(),'receiver thread did not terminate')
        self.sock.close();require(not self.errors,str(self.errors))
        return [{k:v for k,v in s.items() if k not in ('canvas','mask','ranks','tile_ranks','end_body','end_header')} for s in self.states.values()]

def checkpoint_predictor(task,path,device='cpu'):
    """Explicit device only; defaults CPU. No model is loaded on module import."""
    import torch
    from torch import nn
    from ultralytics import YOLO
    from ultralytics.nn.tasks import ClassificationModel
    expected={1:'99caaf0bc189f508a03a9a1b3e2f754c21bd69cc3fa727f3c28f6b2ea23210f4',2:'68470c2399d61d6dd8516dc49d903d84f48e746bf402d156e4ddfe6043ae55c5'}
    require(hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected[task],'receiver checkpoint identity');ck=torch.load(path,map_location='cpu',weights_only=True)
    torch.set_num_threads(1)
    def base_model():
        m=YOLO('yolo11n-cls.yaml',verbose=False).model;ClassificationModel.reshape_outputs(m,2);return m
    if task==1:model=base_model()
    else:
        class MaskAdapter(nn.Module):
            def __init__(self):
                super().__init__();self.base=base_model();self.feature=None;self.base.model[-1].linear.register_forward_pre_hook(self.capture);width=self.base.model[-1].linear.in_features;self.head=nn.Sequential(nn.Linear(width+17,32),nn.ReLU(),nn.Linear(32,2))
            def capture(self,module,args):self.feature=args[0].detach()
            def forward(self,x):
                z=self.base(x[:,:3]);z=z[1] if isinstance(z,tuple) else z;mask=x[:,3:4];coverage=mask.mean((2,3));layout=torch.nn.functional.adaptive_avg_pool2d(mask,(4,4)).flatten(1);delta=self.head(torch.cat((self.feature,layout,coverage),1));return z+(1-coverage)*delta
        require(ck['kind']=='adapter','collision adapter architecture');model=MaskAdapter()
    model.load_state_dict(ck['state_dict']);model=model.to(device).eval()
    @torch.inference_mode()
    def predict(channels,case):
        require(channels.shape==(3 if task==1 else 4,256,256),'receiver input channels');out=model(torch.from_numpy(channels.copy())[None].to(device));out=out[1] if isinstance(out,tuple) else out;return float(out.softmax(1)[0,1])
    return predict
