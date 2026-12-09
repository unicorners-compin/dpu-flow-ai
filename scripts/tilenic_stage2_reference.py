"""Independent integer event models/auditors; no device or inference imports."""
import hashlib,math,struct
MASK=(1<<64)-1
RTT_NS=20_000_000

def require(ok,message):
    if not ok:raise ValueError(message)

def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]
def cluster_key(cluster):return int.from_bytes(hashlib.sha256(cluster.encode()).digest()[:8],'big')

def trace_deadline(rates,bin_ns,start,bits,phase=0):
    require(rates and bin_ns>0 and start>=0 and phase>=0 and bits>0,'invalid trace arguments')
    cursor=start+phase;remaining=bits*1_000_000_000
    while remaining:
        index=cursor//bin_ns;require(index<len(rates),'trace exhausted')
        span=bin_ns-cursor%bin_ns;rate=rates[index];require(type(rate) is int and rate>=0,'invalid rate')
        available=rate*span
        if available>=remaining and rate:
            return cursor+(remaining+rate-1)//rate-phase
        remaining-=available;cursor+=span
    raise ValueError('unreachable empty packet')

def mix64(x):
    x=(x+0x9e3779b97f4a7c15)&MASK;x=((x^(x>>30))*0xbf58476d1ce4e5b9)&MASK;x=((x^(x>>27))*0x94d049bb133111eb)&MASK
    return x^(x>>31)

class GE:
    def __init__(self,seed,cluster,percent):
        require(percent in (0,2,5,10,15),'invalid GE percent')
        self.seed=seed;self.cluster=cluster;self.percent=percent;self.attempts={};self.delivered=set();self.opportunities=0
        self.bad=int(mix64(seed^cluster^0x4745494e4954)*100<percent*(1<<64)) if percent else 0
    def next(self,rank,attempt):
        require(0<=rank<256 and rank not in self.delivered and attempt==self.attempts.get(rank,0)+1,'GE attempt sequence/delivered rank')
        self.attempts[rank]=attempt;self.opportunities+=1
        if not self.percent:self.delivered.add(rank);return 0
        lost=self.bad;u=mix64(self.seed^self.cluster^mix64(rank)^mix64(attempt<<32)^0x47455452414e)
        if self.bad:
            if u*4<1<<64:self.bad=0
        elif u*(4*(100-self.percent))<self.percent*(1<<64):self.bad=1
        if not lost:self.delivered.add(rank)
        return lost

class ARQ:
    def __init__(self,mode,count,window):
        require(mode in (0,1,2) and 0<window<=count<=256,'ARQ configuration')
        self.mode=mode;self.count=count;self.window=window;self.attempts={};self.due={};self.received={};self.release={};self.base=0;self.pending=None;self.previous_emit=0
    def choose(self,now):
        if self.pending is not None:return -1
        inflight=[rank for rank in self.attempts if rank not in self.received or self.received[rank]+RTT_NS>now]
        expired=[rank for rank in inflight if self.due[rank]<=now]
        if self.mode and expired:return min(expired,key=lambda r:(self.due[r],r))
        if self.mode and len(inflight)>=self.window:return -1
        return next((r for r in range(self.count) if r not in self.attempts),-1)
    def begin(self,rank,now):
        require(now>=self.previous_emit and self.choose(now)==rank and rank>=0,'ARQ causal commitment')
        self.pending=(rank,now);self.attempts[rank]=self.attempts.get(rank,0)+1
    def receive(self,rank,emit,lost):
        require(self.pending is not None and self.pending[0]==rank and emit>self.pending[1] and lost in (0,1),'ARQ completion without commitment')
        self.pending=None;self.previous_emit=emit;self.due[rank]=emit+RTT_NS
        if not lost and rank not in self.received:
            self.received[rank]=emit
            if self.mode!=2:self.release[rank]=emit
        if self.mode==2:
            while self.base in self.received:
                self.release[self.base]=emit;self.base+=1

class OverflowQueue:
    def __init__(self,policy,capacity):
        require(policy in (0,1,2) and capacity in (64,128,256),'queue configuration')
        self.policy=policy;self.capacity=capacity;self.entries={};self.seen=set();self.offered=0;self.admitted=0;self.tail=0;self.push=0;self.committed=0
    def admit(self,identity,score,ready,now):
        require(0<=identity<1024 and identity not in self.seen and math.isfinite(score) and ready<=now,'invalid queue admission')
        score=f32(score);entry=(score,self.offered,ready);self.offered+=1;self.seen.add(identity)
        if len(self.entries)<self.capacity:self.entries[identity]=entry;self.admitted+=1;return 1,None
        victim=min(self.entries,key=lambda i:(self.entries[i][0],-self.entries[i][1]))
        if self.policy==2 and score>self.entries[victim][0]:
            del self.entries[victim];self.entries[identity]=entry;self.admitted+=1;self.push+=1;return 1,victim
        self.tail+=1;return 0,None
    def peek(self):
        if not self.entries:return -1
        return min(self.entries,key=lambda i:(self.entries[i][1],)) if self.policy==0 else min(self.entries,key=lambda i:(-self.entries[i][0],self.entries[i][1]))
    def commit(self,identity):
        require(identity==self.peek() and identity>=0,'wrong queue commitment')
        del self.entries[identity];self.committed+=1
    def counters(self):return dict(size=len(self.entries),offered=self.offered,admitted=self.admitted,tail_drop_count=self.tail,pushout_evict_count=self.push,committed=self.committed)

def audit_transport(events,rates,bin_ns,mode,count,window,seed,cluster,percent,phase=0):
    protocol=ARQ(mode,count,window);channel=GE(seed,cluster,percent)
    pending=None;last_time=-1;total_bytes=0;deliveries={};packets=0;link_free=0
    for event in events:
        now=event['ns'];require(type(now) is int and now>=last_time,'event clock regression');last_time=now
        kind=event['type']
        if kind=='commit':
            rank=event['rank'];require(pending is None and now>=link_free and now>=event['ready_ns'],'overlap/future score/idle credit')
            require(event['wire_bytes']==866,'wire size mismatch')
            deadline=trace_deadline(rates,bin_ns,now,6928,phase)
            require(event['deadline_ns']==deadline,'incorrect dynamic integral deadline')
            protocol.begin(rank,now);require(protocol.attempts[rank]==event['attempt'],'wrong retransmission attempt')
            pending=dict(event)
        elif kind=='emit':
            require(pending is not None,'emit without commitment')
            for key in ('rank','attempt','wire_bytes','deadline_ns'):require(event[key]==pending[key],'committed packet changed')
            require(now>=pending['deadline_ns'],'serialization unfinished')
            lost=channel.next(event['rank'],event['attempt']);require(lost==event['lost'],'GE realization mismatch')
            before=dict(protocol.release);protocol.receive(event['rank'],now,lost)
            expected=[dict(rank=r,ns=t) for r,t in sorted(protocol.release.items()) if r not in before]
            require(event['deliveries']==expected,'HOL/OOO/UDP delivery mismatch')
            for item in expected:require(item['rank'] not in deliveries,'duplicate canvas delivery');deliveries[item['rank']]=item['ns']
            packets+=1;total_bytes+=event['wire_bytes'];link_free=now;pending=None
        else:raise ValueError('unknown transport event')
    require(pending is None,'unfinished wire commitment')
    require(all(r in protocol.received for r in deliveries),'lost tile entered canvas')
    return dict(packets=packets,wire_bytes=total_bytes,delivered=len(deliveries),delivery_ns=deliveries,attempts=protocol.attempts)

def audit_queue(events,policy,capacity):
    queue=OverflowQueue(policy,capacity);last=-1
    for event in events:
        require(event['ns']>=last,'queue event clock regression');last=event['ns']
        if event['type']=='admit':
            admitted,victim=queue.admit(event['id'],event['score'],event['ready_ns'],event['ns'])
            require(event['admitted']==admitted and event['evicted']==victim,'wrong push-out/tail admission')
        elif event['type']=='commit':queue.commit(event['id'])
        else:raise ValueError('unknown queue event')
        require(event['counters']==queue.counters(),'queue counters/conservation mismatch')
        counters=queue.counters()
        require(counters['offered']==counters['admitted']+counters['tail_drop_count'],'offer conservation')
        require(counters['size']==counters['admitted']-counters['pushout_evict_count']-counters['committed'],'queue conservation')
    return queue.counters()
