"""32-byte v2 wire codec; data frames remain866 Ethernet wire bytes."""
import struct
HEADER=struct.Struct('!4sBBBBIII6H');END_BODY=struct.Struct('!32sIHH')
SUBMIT,DATA,ACK,NACK,STOP,END,END_ACK,EXPIRED,READY,HOST_SCORE=range(1,11)
FIELDS=('magic','version','kind','flags','task','run','session','frame','tile','rank','attempt','episode','payload_bytes','total_tiles')

def require(ok,message):
    if not ok:raise ValueError(message)

def encode(h,payload=b''):
    row=dict(h,magic=b'TNIC',version=2,payload_bytes=len(payload),total_tiles=256)
    raw=HEADER.pack(*(row[k] for k in FIELDS))+payload;decode(raw);return raw

def decode(raw):
    require(32<=len(raw)<=832,'v2 datagram size');h=dict(zip(FIELDS,HEADER.unpack(raw[:32])));payload=raw[32:]
    require(h['magic']==b'TNIC' and h['version']==2 and h['task'] in (1,2) and h['run'] and h['session'] and h['attempt'] and h['total_tiles']==256,'v2 identity')
    require(h['payload_bytes']==len(payload) and h['flags']&~15==0 and h['flags']&3<=2,'v2 flags/length')
    require(not(h['flags']&4) or h['kind']==NACK,'drop marker on non-NACK')
    kind=h['kind'];require(kind in range(1,11),'v2 kind')
    if kind in (SUBMIT,DATA):require(len(payload)==768 and h['tile']<256 and h['rank']<256,'RGB payload')
    elif kind==HOST_SCORE:require(len(payload)==4 and h['tile']<256,'host score payload')
    elif kind in (END,END_ACK,EXPIRED):require(len(payload)==40 and h['rank']<=256,'END payload')
    else:require(not payload,'unexpected control body')
    return h,payload

def header(case,kind,tile=0,rank=0,attempt=1):
    return dict(kind=kind,flags=case['mode']|(8 if case.get('host',0) else 0),task=case['task'],run=case['run'],session=case['session'],frame=case['frame'],tile=tile,rank=rank,attempt=attempt,episode=case['episode'])
