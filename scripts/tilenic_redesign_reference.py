"""Independent integer/scheduling and event-causality reference for redesign runs."""
import hashlib,struct
OFFSETS=((1,1),(3,3),(1,3),(3,1),(0,0),(2,2),(0,2),(2,0),(1,0),(3,2),(1,2),(3,0),(0,1),(2,3),(0,3),(2,1))
PREEMPT={5,8}
SCORED={0,3,4,5,7,8}

def require(condition,message):
    if not condition:raise ValueError(message)

def source_seed(base,cluster):
    return int.from_bytes(hashlib.sha256(f'{base}\0{cluster}'.encode()).digest()[:4],'big') or 1

def permutation(policy,seed):
    order=list(range(256))
    if policy in {4,5,8,9}:
        order=[(4*y+a)*16+4*x+b for a,b in OFFSETS for y in range(4) for x in range(4)]
    elif policy==6:
        y=x=7;order=[119];direction=0;length=1
        while len(order)<256:
            for _ in range(2):
                dy,dx=((0,1),(1,0),(0,-1),(-1,0))[direction]
                for _ in range(length):
                    y+=dy;x+=dx
                    if 0<=x<16 and 0<=y<16:order.append(y*16+x)
                    if len(order)==256:break
                direction=(direction+1)%4
                if len(order)==256:break
            length+=1
    elif policy==10:
        require(seed!=0,'zero random seed')
        for i in range(255,0,-1):
            seed^=(seed<<13)&0xffffffff;seed^=seed>>17;seed^=(seed<<5)&0xffffffff
            j=seed%(i+1);order[i],order[j]=order[j],order[i]
    require(len(order)==256 and set(order)==set(range(256)),'not a permutation')
    return order

def pixel_score(rgb):
    require(len(rgb)==768,'pixel length')
    red=sat=total=square=0
    for i in range(0,768,3):
        r,g,b=map(int,rgb[i:i+3]);y=(77*r+150*g+29*b)>>8
        red+=max(0,2*r-g-b);sat+=max(r,g,b)-min(r,g,b);total+=y;square+=y*y
    return red*65535//130560+sat*65535//65280+(256*square-total*total)*65535//4261478400

def select(policy,order,done,committed):
    available=[t for t in order if t not in committed]
    if not available:return None
    if policy in PREEMPT:
        if not all(t in done for t in order[:16]):return None
        eligible=[t for t in available if t in done]
        return min(eligible,key=lambda t:(-done[t],t)) if eligible else available[0]
    if policy in {0,7}:
        if len(done)!=256:return None
        return min(available,key=lambda t:(-done[t],t))
    if policy in {3,4}:
        window=order[len(committed)//16*16:len(committed)//16*16+16]
        if not all(t in done for t in window):return None
        return min((t for t in window if t not in committed),key=lambda t:(-done[t],t))
    return available[0] if available[0] in done else None

def bits_to_float(bits):return struct.unpack('<f',struct.pack('<I',bits))[0]

def audit_pixel(tile,actual,tiles):
    require(0<=tile<256 and bytes(actual)==bytes(tiles[tile]),'pixel corruption')

def serialization_ns(wire_bytes,rate_bps):
    require(type(wire_bytes) is int and 0<wire_bytes<=65536,'invalid wire size')
    require(type(rate_bps) is int and rate_bps>0,'invalid rate')
    return (wire_bytes*8_000_000_000+rate_bps-1)//rate_bps

def audit_frame(events,raw,reference_bits,policy,seed,token,frame,rate_bps,frame_record):
    require(raw and len(raw)%24==0,'truncated/empty transcript')
    binary=list(struct.iter_unpack('!6I',raw));order=permutation(policy,seed)
    # Parse score records independently first. Selection is reconstructed from
    # only the subset whose completion timestamp is <= the commitment time.
    done={};done_ns={}
    for e in events:
        require(e['frame']==frame,'wrong frame')
        require(type(e['elapsed_ns']) is int and e['elapsed_ns']>=0,'invalid event timestamp')
        if e['type']=='score':
            t=e['tile'];require(0<=t<256 and t not in done,'duplicate/invalid score')
            require(e['bits']==int(reference_bits[t]),'score bit corruption')
            value=bits_to_float(e['bits'])
            import math
            require(math.isfinite(value),'nonfinite score')
            done[t]=value;done_ns[t]=e['elapsed_ns']
    require(len(done)==256,'missing post-frame scores')
    require(frame_record['frame']==frame and frame_record['reference_tiles']==256 and frame_record['score_reference_checked'] is True,'frame verification identity')
    require(frame_record['reference_check_ns']>0,'missing post-frame check duration')
    committed=set();cursor=0;last=-1;fallback=0;pending=None;previous_emit=frame_record['input_ns'];first_commit=None;first_emit=None
    for e in events:
        require(e['elapsed_ns']>=last,'event timestamp regression');last=e['elapsed_ns']
        if e['type']=='score':continue
        require(e['type'] in ('commit','tx'),'unknown event type')
        t=e['tile'];require(type(t) is int and 0<=t<256,'invalid tile')
        require(e['rank']==cursor,'invalid rank')
        require(e['wire_bytes']==866,'wire byte mismatch')
        duration=serialization_ns(e['wire_bytes'],rate_bps)
        require(e['emit_deadline_ns']==e['commit_ns']+duration,'wrong serialization deadline')
        if e['type']=='commit':
            require(pending is None,'overlapping serializations')
            require(t not in committed,'duplicate packet')
            require(e['elapsed_ns']==e['commit_ns'] and e['commit_ns']>=previous_emit,'wire committed before previous emit/input ready')
            eligible={i:score for i,score in done.items() if done_ns[i]<=e['commit_ns']}
            require(select(policy,order,eligible,committed)==t,'causal scheduler choice mismatch')
            known=int(t in eligible);require(e['known']==known,'future-score known flag')
            expected=int(reference_bits[t]) if known else 0
            require(e['bits']==expected,'commit score bits mismatch')
            if not known:fallback+=1
            if first_commit is None:
                first_commit=e['commit_ns']
                if policy in (0,7):require(first_commit>=max(done_ns.values()),'w256 committed before all scores')
                if policy in (3,4,5,8):
                    needed=max(done_ns[i] for i in order[:16])
                    require(frame_record['window0_ready_ns']>=needed and first_commit>=frame_record['window0_ready_ns'],'window0 readiness violation')
            committed.add(t);pending=dict(e)
        else:
            require(pending is not None,'TX without commitment')
            for key in ('tile','rank','bits','known','wire_bytes','commit_ns','emit_deadline_ns'):
                require(e[key]==pending[key],'TX changed committed '+key)
            require(e['emit_ns']==e['elapsed_ns'] and e['emit_ns']>=e['emit_deadline_ns'],'serialization completed too early')
            require(cursor<len(binary) and binary[cursor]==(0x544e4943,token,frame,cursor,t,e['bits']),'binary six-field mismatch')
            previous_emit=e['emit_ns'];first_emit=e['emit_ns'] if first_emit is None else first_emit
            pending=None;cursor+=1
    require(pending is None,'unemitted committed packet')
    require(cursor==len(binary)==frame_record['tiles'] and cursor>0,'unaccounted transcript/frame count')
    require(frame_record['first_emit_ns']==first_emit,'first emit summary mismatch')
    require(frame_record['elapsed_ns']>=previous_emit,'frame ends before committed packet emitted')
    require(frame_record['fallback_tx_count']==fallback,'fallback summary mismatch')
    return dict(transmitted=cursor,reference_tiles=len(done),fallback=fallback,first_commit_ns=first_commit,first_emit_ns=first_emit,serialization_and_causal_order_exact=True)
