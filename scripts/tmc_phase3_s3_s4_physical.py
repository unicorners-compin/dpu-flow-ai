#!/usr/bin/env python3
"""IEEE TMC Phase 3 (S3 + S4): Real physical dual-DPU closed-loop hardware suite.

Covers:
  - S3-HW: 64-frame continuous multi-stream hardware overflow queue
           (4 x [12 neg + 4 pos], 1500 ms inter-arrival) comparing FIFO,
           Priority-tail, Priority-pushout, and Priority-pushout-TTL (TTL=3000 ms)
           at cap in {64, 256} over 500 kbps and U2-3GPP-Obstructed.
  - S4a-HW: Physical Fire multi-rate sweep (1 Mbps, 2 Mbps, 10 Mbps; complementing
            500 kbps and U2 from Phase 2 B2) for Full, DW-INT8-Preemptive, DW-INT8-Contig.
  - S4b-HW: Physical M4 Obstacle (62 frames, PULP-DroNet v3, MaskAdapter 4ch)
            at 500 kbps (Full, Raster, DW-INT8-w256, DW-INT8-Preemptive, DW-INT8-Contig)
            and U2-3GPP-Obstructed (DW-INT8-Preemptive, DW-INT8-Contig).
  - S4c: Unclamped Matched-FPR Full calibration on RTX 4090 D (no 0.80 floor!)
         for both Fire (FP=1/32 @ tau~0.228) and Obstacle (val/test-oracle matched to
         DW-INT8-Contig).

Topology (zero host VF/netdev mutation, compin-sdp-echo.service on .53 untouched):
  Host node02 (RTX 4090 D GPU 1, eno2 192.168.0.2)
    --[side 0: UDP over eth2 192.168.0.53:23992]--> DPU2 (.53, Sender, lcores 14-15, SSO + DPDK eth0)
    --[side 1: Physical 100GbE Switch, 0002:02:00.0]--> DPU1 (.52, Relay, lcores 14-15, SSO + DPDK eth0)
    --[side 0: UDP over eth2 192.168.0.52:23992]--> Host node02 B2Receiver (GPU 1, 192.168.0.2:23993)
"""
import argparse
import collections
import ctypes
import hashlib
import io
import json
import math
import os
import shlex
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('TILENIC_DATA_ROOT', './data'))
PHASE2_JSON = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase2-b2-physical.json'
DEFAULT_OUT = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase3-s3-s4-physical.json'
DEFAULT_CKPT_DIR = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase3-ckpt'

DATA_WIRE_BYTES = 866
CTRL_WIRE_BYTES = 98
ALARM_THRESHOLD = 0.80
DRONET_ZIP_SHA256 = 'b6bbae10dbeb7505e90d3368c76fae5869324533f72b475e770f221721db65c5'

sys.path.insert(0, str(REPO_ROOT / 'scripts'))
from run_tilenic_redesign_stage2 import sha, write_jobs  # noqa: E402
from tilenic_stage2_wire import (  # noqa: E402
    SUBMIT, DATA, ACK, NACK, STOP, END, END_ACK, EXPIRED, READY,
    END_BODY, encode, decode, header, require,
)
from tilenic_stage2_reference import trace_deadline, cluster_key, mix64, f32  # noqa: E402
from tilenic_redesign_reference import permutation, select  # noqa: E402
from tilenic_stage2_receiver import Stage2Receiver, checkpoint_predictor  # noqa: E402

# ---------------------------------------------------------------------------
# Patched C sources staged into isolated temporary build dir
# ---------------------------------------------------------------------------

PATCHED_QUEUE_H = r"""#ifndef TILENIC_QUEUE_OVERFLOW_H
#define TILENIC_QUEUE_OVERFLOW_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#define TN_QUEUE_MAX 256u
#define TN_QUEUE_IDS 16384u /* Up to 64-frame continuous multi-stream episode. */
enum tn_queue_policy { TN_FIFO_TAIL=0, TN_PRIORITY_TAIL=1, TN_PRIORITY_PUSHOUT=2 };
struct tn_queue_entry { unsigned id; float score; uint64_t serial, ready_ns; };
struct tn_queue {
    unsigned policy, capacity, count;
    uint8_t seen[TN_QUEUE_IDS];
    struct tn_queue_entry entries[TN_QUEUE_MAX];
    uint64_t offered, admitted, tail_drop_count, pushout_evict_count, committed;
};
static inline int tn_queue_init(struct tn_queue *q, unsigned policy, unsigned capacity) {
    if (!q || policy > TN_PRIORITY_PUSHOUT || !(capacity==64 || capacity==128 || capacity==256))
        return -1;
    memset(q,0,sizeof(*q)); q->policy=policy; q->capacity=capacity; return 0;
}
static inline int tn_queue_admit(struct tn_queue *q, unsigned id, float score,
                                 uint64_t ready_ns, uint64_t now_ns, unsigned *evicted) {
    if (!q || !evicted || id >= TN_QUEUE_IDS || q->seen[id] || !isfinite(score) || ready_ns > now_ns)
        return -1;
    *evicted=UINT_MAX; q->seen[id]=1;
    struct tn_queue_entry incoming={id,score,q->offered++,ready_ns};
    if (q->count < q->capacity) {
        q->entries[q->count++]=incoming; q->admitted++; return 1;
    }
    unsigned worst=0;
    for (unsigned i=1;i<q->count;i++)
        if (q->entries[i].score < q->entries[worst].score ||
            (q->entries[i].score == q->entries[worst].score && q->entries[i].serial > q->entries[worst].serial)) worst=i;
    if (q->policy == TN_PRIORITY_PUSHOUT && score > q->entries[worst].score) {
        *evicted=q->entries[worst].id;
        q->entries[worst]=incoming; q->pushout_evict_count++; q->admitted++; return 1;
    }
    q->tail_drop_count++; return 0;
}
static inline int tn_queue_peek(const struct tn_queue *q) {
    if (!q || !q->count) return -1;
    unsigned best=0;
    for (unsigned i=1;i<q->count;i++) {
        int better = q->policy == TN_FIFO_TAIL ? q->entries[i].serial < q->entries[best].serial :
            q->entries[i].score > q->entries[best].score ||
            (q->entries[i].score == q->entries[best].score && q->entries[i].serial < q->entries[best].serial);
        if (better) best=i;
    }
    return (int)q->entries[best].id;
}
static inline int tn_queue_commit(struct tn_queue *q, unsigned id) {
    if (!q || tn_queue_peek(q)!=(int)id) return -1;
    for (unsigned i=0;i<q->count;i++) if (q->entries[i].id==id) {
        q->entries[i]=q->entries[--q->count]; q->committed++; return 0;
    }
    return -1;
}
#endif
"""

PATCHED_SCHEDULE_H = r"""#ifndef TILENIC_SCHEDULE_H
#define TILENIC_SCHEDULE_H
#include <stdint.h>
#include <string.h>
#include <math.h>
/* Scores and commitment are owned by the coordinator, never the worker. */
enum { TN_PRIORITY=0,TN_RASTER=1,TN_FULL=2,TN_WINDOW=3,TN_STRIDED=4,
       TN_PREEMPT=5,TN_CENTER=6,TN_PIXEL=7,TN_PIXEL_PREEMPT=8,
       TN_STRIDED_RAW=9,TN_RANDOM=10,TN_CONTIG=11 };
struct tn_schedule {
 unsigned policy,permutation[256],position[256],heap[256],heap_n;
 unsigned completed_n,committed_n,fallback_count;
 uint8_t completed[256],committed[256];float scores[256];
 float c_base[256],c_rmax[16];int c_rbest[16];unsigned c_next;uint8_t c_ready;
};
static const unsigned tn_offsets[16][2]={{1,1},{3,3},{1,3},{3,1},{0,0},{2,2},{0,2},{2,0},{1,0},{3,2},{1,2},{3,0},{0,1},{2,3},{0,3},{2,1}};
static inline int tn_preempt(unsigned p){return p==TN_PREEMPT||p==TN_PIXEL_PREEMPT;}
static inline int tn_scored(unsigned p){return p==TN_PRIORITY||p==TN_WINDOW||p==TN_STRIDED||tn_preempt(p)||p==TN_PIXEL||p==TN_CONTIG;}
static inline uint32_t tn_rng(uint32_t *s){uint32_t x=*s;x^=x<<13;x^=x>>17;x^=x<<5;return *s=x;}
static inline void tn_contig_init(const float * restrict s,float gamma,float * restrict base,float * restrict rmax,int * restrict rbest,unsigned * restrict first_tile){
 float mean=0.0f,var=0.0f;
 float v[256] __attribute__((aligned(64)));
 for(int i=0;i<256;i++)mean+=s[i];
 mean*=(1.0f/256.0f);
 for(int i=0;i<256;i++){float d=s[i]-mean;var+=d*d;}
 float inv_sd=(var>1e-10f)?(1.0f/sqrtf(var*(1.0f/256.0f))):1.0f;
 for(int i=0;i<256;i++)v[i]=(s[i]-mean)*inv_sd;
 int best_y=0;float best_val=-1e30f;
 for(int y=0;y<16;y++){
  int y0=(y>0)?y-1:0,y1=(y<15)?y+1:15;
  float rm=-1e30f;int rb=y*16;
  for(int x=0;x<16;x++){
   int x0=(x>0)?x-1:0,x1=(x<15)?x+1:15;
   float a=0.0f;
   for(int yy=y0;yy<=y1;yy++)for(int xx=x0;xx<=x1;xx++)a+=v[yy*16+xx];
   float dy=(float)y-7.5f,dx=(float)x-7.5f;
   float val=a*(1.0f/9.0f)-gamma*(dy*dy+dx*dx)*(1.0f/112.5f);
   int idx=y*16+x;base[idx]=val;
   if(val>rm){rm=val;rb=idx;}
  }
  rmax[y]=rm;rbest[y]=rb;
  if(rm>best_val){best_val=rm;best_y=y;}
 }
 *first_tile=(unsigned)rbest[best_y];
}
static inline unsigned tn_contig_step(float * restrict base,float * restrict rmax,int * restrict rbest,int prev_best,float beta){
 base[prev_best]=-1e30f;
 int y=prev_best>>4,x=prev_best&15;
 int y0=(y>0)?y-1:0,y1=(y<15)?y+1:15;
 int x0=(x>0)?x-1:0,x1=(x<15)?x+1:15;
 for(int yy=y0;yy<=y1;yy++){
  for(int xx=x0;xx<=x1;xx++)if((yy!=y||xx!=x)&&base[yy*16+xx]>-1e20f)base[yy*16+xx]+=beta;
  float rm=-1e30f;int rb=yy*16;const float *row=&base[yy*16];
  for(int xx=0;xx<16;xx++)if(row[xx]>rm){rm=row[xx];rb=yy*16+xx;}
  rmax[yy]=rm;rbest[yy]=rb;
 }
 int best_y=0;float best_val=rmax[0];
 for(int yy=1;yy<16;yy++)if(rmax[yy]>best_val){best_val=rmax[yy];best_y=yy;}
 return (unsigned)rbest[best_y];
}
static inline int tn_init(struct tn_schedule *s,unsigned policy,uint32_t seed){
 memset(s,0,sizeof(*s));if(policy>TN_CONTIG)return -1;s->policy=policy;
 for(unsigned i=0;i<256;i++)s->permutation[i]=i;
 if(policy==TN_STRIDED||tn_preempt(policy)||policy==TN_STRIDED_RAW){unsigned n=0;
  for(unsigned k=0;k<16;k++)for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++)s->permutation[n++]=(4*y+tn_offsets[k][0])*16+4*x+tn_offsets[k][1];
 } else if(policy==TN_CENTER){
  int y=7,x=7,dy[4]={0,1,0,-1},dx[4]={1,0,-1,0};unsigned n=0,dir=0;
  s->permutation[n++]=7*16+7;
  for(int len=1;n<256;len++)for(int twice=0;twice<2&&n<256;twice++,dir=(dir+1)%4)for(int j=0;j<len&&n<256;j++){
   y+=dy[dir];x+=dx[dir];if(y>=0&&y<16&&x>=0&&x<16)s->permutation[n++]=(unsigned)(y*16+x);
  }
 } else if(policy==TN_RANDOM){if(!seed)return -1;for(unsigned i=255;i;i--){unsigned j=tn_rng(&seed)%(i+1),v=s->permutation[i];s->permutation[i]=s->permutation[j];s->permutation[j]=v;}}
 uint8_t seen[256]={0};for(unsigned i=0;i<256;i++){unsigned t=s->permutation[i];if(t>=256||seen[t]++)return -1;s->position[t]=i;}return 0;
}
static inline uint32_t tn_pixel(const uint8_t *rgb){
 uint64_t red=0,sat=0,sum=0,square=0;
 for(unsigned i=0;i<256;i++){
  unsigned r=rgb[3*i],g=rgb[3*i+1],b=rgb[3*i+2];int e=2*(int)r-(int)g-(int)b;
  unsigned hi=r>g?r:g,lo=r<g?r:g;hi=hi>b?hi:b;lo=lo<b?lo:b;
  unsigned y=(77*r+150*g+29*b)>>8;red+=e>0?(unsigned)e:0;sat+=hi-lo;sum+=y;square+=(uint64_t)y*y;
 }
 uint64_t variance=256*square-sum*sum;
 return (uint32_t)(red*65535/130560+sat*65535/65280+variance*65535/UINT64_C(4261478400));
}
static inline int tn_better(const struct tn_schedule *s,unsigned a,unsigned b){return s->scores[a]>s->scores[b]||(s->scores[a]==s->scores[b]&&a<b);}
static inline void tn_push(struct tn_schedule *s,unsigned t){unsigned i=s->heap_n++;while(i){unsigned p=(i-1)/2;if(!tn_better(s,t,s->heap[p]))break;s->heap[i]=s->heap[p];i=p;}s->heap[i]=t;}
static inline unsigned tn_pop(struct tn_schedule *s){unsigned out=s->heap[0],v=s->heap[--s->heap_n],i=0;
 while(2*i+1<s->heap_n){unsigned k=2*i+1;if(k+1<s->heap_n&&tn_better(s,s->heap[k+1],s->heap[k]))k++;if(!tn_better(s,s->heap[k],v))break;s->heap[i]=s->heap[k];i=k;}if(s->heap_n)s->heap[i]=v;return out;
}
static inline int tn_complete(struct tn_schedule *s,unsigned tile,float score){
 if(tile>=256||s->completed[tile]||!isfinite(score))return -1;
 s->scores[tile]=score;s->completed[tile]=1;s->completed_n++;
 if(tn_preempt(s->policy)&&!s->committed[tile])tn_push(s,tile);return 0;
}
static inline int tn_choose(struct tn_schedule *s){
 if(s->committed_n==256)return -2;
 unsigned p=s->policy,rank=s->committed_n;
 if(tn_preempt(p)){
  for(unsigned k=0;k<16;k++)if(!s->completed[s->permutation[k]])return -1;
  while(s->heap_n&&s->committed[s->heap[0]])tn_pop(s);
  if(s->heap_n)return (int)s->heap[0];
  for(unsigned i=0;i<256;i++)if(!s->committed[s->permutation[i]])return (int)s->permutation[i];
 } else if(p==TN_CONTIG){
  if(s->completed_n!=256)return -1;
  if(!s->c_ready){tn_contig_init(s->scores,0.0f,s->c_base,s->c_rmax,s->c_rbest,&s->c_next);s->c_ready=1;}
  return (int)s->c_next;
 } else if(p==TN_PRIORITY||p==TN_PIXEL){
  if(s->completed_n!=256)return -1;
  int best=-1;for(unsigned t=0;t<256;t++)if(!s->committed[t]&&(best<0||tn_better(s,t,(unsigned)best)))best=(int)t;return best;
 } else if(p==TN_WINDOW||p==TN_STRIDED){
  unsigned first=rank/16*16;int best=-1;
  for(unsigned i=first;i<first+16;i++){unsigned t=s->permutation[i];if(!s->completed[t])return -1;if(!s->committed[t]&&(best<0||tn_better(s,t,(unsigned)best)))best=(int)t;}return best;
 } else {
  unsigned t=s->permutation[rank];return s->completed[t]?(int)t:-1;
 }
 return -1;
}
static inline int tn_commit(struct tn_schedule *s,unsigned t){
 if(t>=256||s->committed[t]||tn_choose(s)!=(int)t)return -1;
 if(!s->completed[t]){if(!tn_preempt(s->policy))return -1;s->fallback_count++;}
 s->committed[t]=1;s->committed_n++;
 if(tn_preempt(s->policy)&&s->heap_n&&s->heap[0]==t)tn_pop(s);
 if(s->policy==TN_CONTIG&&s->committed_n<256)s->c_next=tn_contig_step(s->c_base,s->c_rmax,s->c_rbest,(int)t,0.5f);
 return 0;
}
#endif
"""

PATCHED_COMMON_H = r"""#ifndef TILENIC_STAGE2_COMMON_H
#define TILENIC_STAGE2_COMMON_H
#include "tilenic_stage2_io.h"
#include "tilenic_trace_service.h"
#include "tilenic_loss_arq.h"
#include "tilenic_queue_overflow.h"
#include "tilenic_schedule.h"
#include "tilenic_model_identity.h"
#include <stdatomic.h>
#include <inttypes.h>
#include <pthread.h>
#define TN2_MAX_FRAMES 64u
#define TN2_EVENT_CAP 250000u
struct tn2_spec {uint32_t run,session,frame;unsigned task,mode,policy,percent,host,episode;int queue_policy;unsigned capacity;uint64_t seed,cluster,phase;};
struct tn2_options {const char *jobs,*model,*sha,*crc,*trace,*front,*back,*peer_front,*peer_back;uint64_t rate,horizon,rev_stop_seed,stream_interval_ns,ttl_ns;unsigned rev_stop_loss_pct,stream_group;};
static inline struct tn2_options tn2_options(int argc,char **argv){
 struct tn2_options o={0};o.horizon=UINT64_C(60000000000);
 for(int i=1;i<argc;i+=2){if(i+1>=argc)tn2_fail("missing option value");const char *k=argv[i],*v=argv[i+1];
  if(!strcmp(k,"--jobs"))o.jobs=v;else if(!strcmp(k,"--model"))o.model=v;else if(!strcmp(k,"--sha"))o.sha=v;else if(!strcmp(k,"--crc"))o.crc=v;
  else if(!strcmp(k,"--trace"))o.trace=v;else if(!strcmp(k,"--rate"))o.rate=strtoull(v,NULL,10);
  else if(!strcmp(k,"--front"))o.front=v;else if(!strcmp(k,"--back"))o.back=v;else if(!strcmp(k,"--peer-front"))o.peer_front=v;else if(!strcmp(k,"--peer-back"))o.peer_back=v;
  else if(!strcmp(k,"--horizon-ms"))o.horizon=strtoull(v,NULL,10)*UINT64_C(1000000);
  else if(!strcmp(k,"--rev-stop-loss-pct"))o.rev_stop_loss_pct=(unsigned)strtoul(v,NULL,10);
  else if(!strcmp(k,"--rev-stop-seed"))o.rev_stop_seed=strtoull(v,NULL,10);
  else if(!strcmp(k,"--stream-group"))o.stream_group=(unsigned)strtoul(v,NULL,10);
  else if(!strcmp(k,"--stream-interval-ms"))o.stream_interval_ns=strtoull(v,NULL,10)*UINT64_C(1000000);
  else if(!strcmp(k,"--ttl-ms"))o.ttl_ns=strtoull(v,NULL,10)*UINT64_C(1000000);
  else tn2_fail("unknown option");
 }
 if(!o.jobs||!o.front||!o.back||!o.peer_front||!o.peer_back||(!o.trace&&!o.rate)||!o.horizon||o.rev_stop_loss_pct>=100||o.stream_group>TN2_MAX_FRAMES)tn2_fail("incomplete runtime options");return o;
}
static inline unsigned tn2_read_specs(const char *path,struct tn2_spec *out){
 FILE *f=fopen(path,"r");if(!f)tn2_fail("jobs open");unsigned n=0;char line[512];
 while(fgets(line,sizeof(line),f)){if(n==64)tn2_fail("too many frames");struct tn2_spec *s=&out[n];char tail;
 int fields=sscanf(line,"%u %u %u %u %u %u %u %u %u %d %u %" SCNu64 " %" SCNu64 " %" SCNu64 " %c",&s->run,&s->session,&s->frame,&s->task,&s->mode,&s->policy,&s->percent,&s->host,&s->episode,&s->queue_policy,&s->capacity,&s->seed,&s->cluster,&s->phase,&tail);
 if(fields!=14||s->frame!=n||!s->run||!s->session||s->task<1||s->task>2||s->mode>2||s->policy>11||s->host>1||s->queue_policy< -1||s->queue_policy>2||s->episode>65535)tn2_fail("invalid frozen job");
 if(s->queue_policy>=0&&(s->mode!=TN_UDP||s->host||s->capacity>256))tn2_fail("queue episode configuration");n++;
 }if(ferror(f)||!n)tn2_fail("jobs read");fclose(f);return n;
}
static inline int tn2_matches(const struct tn2_header *h,const struct tn2_spec *s){return ntohl(h->run)==s->run&&ntohl(h->session)==s->session&&ntohl(h->frame)==s->frame&&h->task==s->task&&ntohs(h->episode)==s->episode&&(h->flags&3)==s->mode&&!!(h->flags&TN2_HOST_PLACEMENT)==s->host;}
static inline struct tn2_header tn2_head(const struct tn2_spec *s,unsigned kind,unsigned tile,unsigned rank,unsigned attempt,unsigned payload){return tn2_make((uint8_t)kind,(uint8_t)(s->mode|(s->host?8:0)),(uint8_t)s->task,s->run,s->session,s->frame,tile,rank,attempt,s->episode,payload);}
static inline void tn2_load_trace(const struct tn2_options *o,struct tn_trace *t,uint64_t **storage){
 memset(t,0,sizeof(*t));if(!o->trace){*storage=malloc(sizeof(uint64_t));if(!*storage)tn2_fail("trace memory");**storage=o->rate;t->bps=*storage;t->bins=1;t->bin_ns=UINT64_C(300000000000);return;}
 FILE *f=fopen(o->trace,"r");if(!f)tn2_fail("trace open");unsigned n;uint64_t bin;if(fscanf(f,"TNTRACE2 %u %" SCNu64,&n,&bin)!=2||!n||n>1000000||!bin)tn2_fail("trace header");*storage=calloc(n,sizeof(uint64_t));if(!*storage)tn2_fail("trace allocation");
 for(unsigned i=0;i<n;i++)if(fscanf(f,"%" SCNu64,*storage+i)!=1)tn2_fail("trace rates");char extra;if(fscanf(f," %c",&extra)!=EOF||ferror(f))tn2_fail("trace trailing bytes");fclose(f);t->bps=*storage;t->bins=n;t->bin_ns=bin;
}
struct tn2_event {const char *type;uint64_t ns,deadline,extra;unsigned frame,tile,rank,attempt,bits,known,wire;};
static struct tn2_event tn2_events[TN2_EVENT_CAP];static unsigned tn2_event_count;
static inline void tn2_record(const char *type,uint64_t ns,unsigned frame,unsigned tile,unsigned rank,unsigned attempt,unsigned bits,unsigned known,unsigned wire,uint64_t deadline,uint64_t extra){
 if(tn2_event_count>=TN2_EVENT_CAP)tn2_fail("event capacity");tn2_events[tn2_event_count++]=(struct tn2_event){type,ns,deadline,extra,frame,tile,rank,attempt,bits,known,wire};
}
static inline void tn2_flush_events(void){for(unsigned i=0;i<tn2_event_count;i++){struct tn2_event *e=&tn2_events[i];printf("{\"type\":\"%s\",\"ns\":%" PRIu64 ",\"frame\":%u,\"tile\":%u,\"rank\":%u,\"attempt\":%u,\"bits\":%u,\"known\":%u,\"wire_bytes\":%u,\"deadline_ns\":%" PRIu64 ",\"extra\":%" PRIu64 "}\n",e->type,e->ns,e->frame,e->tile,e->rank,e->attempt,e->bits,e->known,e->wire,e->deadline,e->extra);}tn2_event_count=0;}
#endif
"""

PATCHED_IO_H = r"""#ifndef TILENIC_STAGE2_IO_H
#define TILENIC_STAGE2_IO_H
/* Hybrid physical v2 transport for zero-host-mutation closed-loop runs:
 *   side=0 (front, Host <-> DPU): AF_INET UDP over eth2 management LAN.
 *   side=1 (back,  DPU2 <-> DPU1): DPDK 0002:02:00.0 (eth0) across 100GbE switch.
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>
#include <sys/socket.h>
#include <fcntl.h>
#include <unistd.h>
#include <arpa/inet.h>
#include "r_socket_wire_v2.h"
static inline uint64_t tn2_now(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))abort();return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static inline void tn2_fail(const char *s){fprintf(stderr,"FATAL %s\n",s);exit(2);}

#ifdef TN_STAGE2_DPDK
#include <rte_ethdev.h>
#include <rte_ip.h>
#include <rte_udp.h>
#include <rte_mbuf.h>
#include <rte_eal.h>
#include <rte_launch.h>
#include "pipeline_dispatch.h"

struct tn2_peer { struct sockaddr_in address; };
struct tn2_io {
 unsigned relay;
 int fd;
 struct tn2_peer front_peer;
 uint16_t dpdk_port;
 struct rte_mempool *pool;
 struct rte_ether_addr mac;
 uint8_t peer_mac[6];
 uint32_t my_ip, peer_ip;
};

static inline struct sockaddr_in tn2_address(const char *text){
 char ip[64];unsigned port;char tail;
 if(sscanf(text,"%63[^:]:%u%c",ip,&port,&tail)!=2||port>65535)tn2_fail("invalid endpoint");
 struct sockaddr_in a={0};a.sin_family=AF_INET;a.sin_port=htons((uint16_t)port);
 if(inet_pton(AF_INET,ip,&a.sin_addr)!=1||a.sin_addr.s_addr==0)tn2_fail("invalid IPv4 endpoint");
 return a;
}
static inline void tn2_set_sockbufs(int fd,int bytes){
#ifdef SO_RCVBUFFORCE
 if(setsockopt(fd,SOL_SOCKET,SO_RCVBUFFORCE,&bytes,sizeof(bytes))!=0)
#endif
 {setsockopt(fd,SOL_SOCKET,SO_RCVBUF,&bytes,sizeof(bytes));}
#ifdef SO_SNDBUFFORCE
 if(setsockopt(fd,SOL_SOCKET,SO_SNDBUFFORCE,&bytes,sizeof(bytes))!=0)
#endif
 {setsockopt(fd,SOL_SOCKET,SO_SNDBUF,&bytes,sizeof(bytes));}
}
static inline void tn2_io_send_dpdk(struct tn2_io *io,const uint8_t *data,unsigned size){
 struct rte_mbuf *m=rte_pktmbuf_alloc(io->pool);if(!m)tn2_fail("TX mbuf allocation");
 uint8_t *p=(uint8_t*)rte_pktmbuf_append(m,(uint16_t)(size+42));if(!p)tn2_fail("TX append");
 memset(p,0,size+42);
 memcpy(p,io->peer_mac,6);memcpy(p+6,io->mac.addr_bytes,6);p[12]=8;
 struct rte_ipv4_hdr *ip=(void*)(p+14);
 ip->version_ihl=0x45;ip->total_length=htons((uint16_t)(size+28));ip->time_to_live=64;ip->next_proto_id=17;
 ip->src_addr=io->my_ip;ip->dst_addr=io->peer_ip;ip->hdr_checksum=rte_ipv4_cksum(ip);
 struct rte_udp_hdr *u=(void*)(ip+1);
 u->src_port=htons(23992);u->dst_port=htons(23992);u->dgram_len=htons((uint16_t)(size+8));
 memcpy(u+1,data,size);u->dgram_cksum=rte_ipv4_udptcp_cksum(ip,u);
 uint64_t limit=tn2_now()+UINT64_C(5000000000);
 while(!rte_eth_tx_burst(io->dpdk_port,0,&m,1)){if(tn2_now()>limit)tn2_fail("TX timeout");rte_pause();}
}
static inline void tn2_io_open(struct tn2_io *io,unsigned relay,const char *front,const char *back,const char *peer_front,const char *peer_back){
 (void)back;(void)peer_back;memset(io,0,sizeof(*io));io->relay=relay;
 io->fd=socket(AF_INET,SOCK_DGRAM,0);if(io->fd<0)tn2_fail("front UDP socket");
 int one=1;setsockopt(io->fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));
 tn2_set_sockbufs(io->fd,8*1024*1024);
 struct sockaddr_in bind_addr=tn2_address(front);
 if(bind(io->fd,(struct sockaddr*)&bind_addr,sizeof(bind_addr))||fcntl(io->fd,F_SETFL,O_NONBLOCK))tn2_fail("front UDP bind");
 io->front_peer.address=tn2_address(peer_front);
 if(rte_lcore_count()!=2||rte_eth_dev_count_avail()!=1||rte_eth_dev_get_port_by_name("0002:02:00.0",&io->dpdk_port))tn2_fail("DPDK port/core identity");
 io->pool=rte_pktmbuf_pool_create("tn2_pool",4095,0,0,RTE_MBUF_DEFAULT_BUF_SIZE,rte_socket_id());if(!io->pool)tn2_fail("mbuf pool");
 struct rte_eth_conf conf={0};
 fprintf(stderr,"TN2_INIT hybrid configure dpdk_port=%u relay=%u\n",io->dpdk_port,relay);
 if(rte_eth_dev_configure(io->dpdk_port,1,1,&conf)||rte_eth_rx_queue_setup(io->dpdk_port,0,256,rte_socket_id(),NULL,io->pool)||rte_eth_tx_queue_setup(io->dpdk_port,0,256,rte_socket_id(),NULL))tn2_fail("DPDK queue setup");
 if(rte_eth_dev_start(io->dpdk_port)||rte_eth_macaddr_get(io->dpdk_port,&io->mac))tn2_fail("DPDK port start/MAC");
 const uint8_t emac[6]={2,0xdc,0,0,(uint8_t)(relay?0x52:0x53),0};
 const uint8_t pmac[6]={2,0xdc,0,0,(uint8_t)(relay?0x53:0x52),0};
 if(memcmp(io->mac.addr_bytes,emac,6))tn2_fail("unexpected physical eth0 MAC");
 memcpy(io->peer_mac,pmac,6);
 io->my_ip=htonl(relay?0xc6123502u:0xc6123501u);
 io->peer_ip=htonl(relay?0xc6123501u:0xc6123502u);
 uint64_t ldead=tn2_now()+UINT64_C(15000000000);struct rte_eth_link link;
 do{rte_eth_link_get_nowait(io->dpdk_port,&link);if(link.link_status)break;rte_delay_us_sleep(10000);}while(tn2_now()<ldead);
 if(!link.link_status)tn2_fail("physical link down timeout");
 fprintf(stderr,"TN2_INIT hybrid link_up speed=%u duplex=%u\n",link.link_speed,link.link_duplex);
}
static inline int tn2_dpdk_rx_valid(struct tn2_io *io,uint8_t *out,unsigned *out_len){
 struct rte_mbuf *m;if(!rte_eth_rx_burst(io->dpdk_port,0,&m,1))return 0;
 int ok=0;unsigned plen=0;
 if(!rte_pktmbuf_linearize(m)&&rte_pktmbuf_pkt_len(m)>=74){
  const uint8_t *p=rte_pktmbuf_mtod(m,const uint8_t*);
  const struct rte_ipv4_hdr *ip=(const struct rte_ipv4_hdr*)(p+14);
  const struct rte_udp_hdr *udp=(const struct rte_udp_hdr*)(ip+1);
  unsigned ulen=ntohs(udp->dgram_len);
  if(p[12]==8&&!p[13]&&ip->version_ihl==0x45&&ip->next_proto_id==17&&!(ntohs(ip->fragment_offset)&0x3fff)&&
     ip->src_addr==io->peer_ip&&ip->dst_addr==io->my_ip&&udp->src_port==htons(23992)&&udp->dst_port==htons(23992)&&
     !rte_ipv4_cksum((struct rte_ipv4_hdr*)ip)&&ulen>=40&&ulen<=TN2_DATAGRAM_MAX+8&&
     ntohs(ip->total_length)==ulen+20&&rte_pktmbuf_pkt_len(m)>=ulen+34&&
     (!udp->dgram_cksum||!rte_ipv4_udptcp_cksum_verify((struct rte_ipv4_hdr*)ip,(struct rte_udp_hdr*)udp))){
   plen=ulen-8;memcpy(out,udp+1,plen);ok=1;
  }
 }
 rte_pktmbuf_free(m);if(!ok)return -1;*out_len=plen;return 1;
}
static inline int tn2_io_receive(struct tn2_io *io,unsigned side,uint8_t *out,struct tn2_peer *peer){
 for(unsigned rxtry=0;rxtry<32;rxtry++){
  if(!side){
   socklen_t length=sizeof(peer->address);
   ssize_t n=recvfrom(io->fd,out,TN2_DATAGRAM_MAX,0,(struct sockaddr*)&peer->address,&length);
   if(n<0){if(errno==EAGAIN||errno==EWOULDBLOCK)return 0;tn2_fail("front recvfrom");}
   if(n>=32&&memcmp(out,"TNIC",4)==0)return (int)n;
   continue;
  }
  unsigned plen=0;int st=tn2_dpdk_rx_valid(io,out,&plen);
  if(st==0)return 0;
  if(st<0)continue;
  if(io->relay&&plen==32&&memcmp(out,"TNHL",4)==0){uint8_t rep[32];memcpy(rep,out,32);memcpy(rep,"TNHA",4);tn2_io_send_dpdk(io,rep,32);continue;}
  if(plen>=32&&memcmp(out,"TNIC",4)==0)return (int)plen;
 }
 return 0;
}
static inline void tn2_io_send(struct tn2_io *io,unsigned side,const uint8_t *data,unsigned size,const struct tn2_peer *override){
 if(!side){
  const struct tn2_peer *peer=override?override:&io->front_peer;
  uint64_t dead=tn2_now()+UINT64_C(200000000);
  for(;;){
   ssize_t n=sendto(io->fd,data,size,0,(const struct sockaddr*)&peer->address,sizeof(peer->address));
   if(n==(ssize_t)size)return;
   if((errno==EAGAIN||errno==EWOULDBLOCK||errno==ENOBUFS)&&tn2_now()<dead){rte_delay_us_sleep(50);continue;}
   tn2_fail("front sendto");
  }
 }
 tn2_io_send_dpdk(io,data,size);
}
static inline int tn2_cmp_u64(const void *a,const void *b){uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b;return (x>y)-(x<y);}
static inline void tn2_io_handshake(struct tn2_io *io,uint64_t *first_rtt,uint64_t *warm_med){
 uint64_t rtts[7]={0};unsigned got=0;
 uint64_t dead=tn2_now()+UINT64_C(15000000000);
 for(unsigned seq=1;seq<=7;seq++){
  for(;;){
   uint8_t probe[32]={0};memcpy(probe,"TNHL",4);uint32_t s_be=htonl(seq);uint64_t t0=tn2_now();
   memcpy(probe+4,&s_be,4);memcpy(probe+8,&t0,8);
   tn2_io_send_dpdk(io,probe,32);
   uint64_t wait_until=t0+UINT64_C(25000000);
   int matched=0;
   while(tn2_now()<wait_until){
    uint8_t buf[TN2_DATAGRAM_MAX];unsigned plen=0;
    int st=tn2_dpdk_rx_valid(io,buf,&plen);
    if(st>0&&plen==32&&memcmp(buf,"TNHA",4)==0){
     uint32_t rseq=0;uint64_t rt0=0;memcpy(&rseq,buf+4,4);memcpy(&rt0,buf+8,8);
     if(ntohl(rseq)==seq){rtts[seq-1]=tn2_now()-rt0;matched=1;got++;break;}
    }
   }
   if(matched)break;
   if(tn2_now()>dead)tn2_fail("100GbE switch L2 handshake timeout");
  }
 }
 if(got!=7)tn2_fail("handshake count");
 *first_rtt=rtts[0];
 qsort(rtts+1,6,sizeof(uint64_t),tn2_cmp_u64);
 *warm_med=(rtts[3]+rtts[4])/2;
}
static inline void tn2_io_close(struct tn2_io *io){
 close(io->fd);rte_eth_dev_stop(io->dpdk_port);rte_eth_dev_close(io->dpdk_port);rte_mempool_free(io->pool);
}
#else
struct tn2_peer {struct sockaddr_in address;};
struct tn2_io {int fd[2];struct tn2_peer peers[2];};
static inline int tn2_cmp_u64(const void *a,const void *b){uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b;return (x>y)-(x<y);}
static inline struct sockaddr_in tn2_address(const char *text){
 char ip[64];unsigned port;char tail;if(sscanf(text,"%63[^:]:%u%c",ip,&port,&tail)!=2||port>65535)tn2_fail("invalid endpoint");
 struct sockaddr_in a={0};a.sin_family=AF_INET;a.sin_port=htons((uint16_t)port);
 if(inet_pton(AF_INET,ip,&a.sin_addr)!=1||(ntohl(a.sin_addr.s_addr)>>24)!=127)tn2_fail("CPU backend permits loopback only");return a;
}
static inline void tn2_io_open(struct tn2_io *io,unsigned relay,const char *front,const char *back,const char *peer_front,const char *peer_back){
 (void)relay;const char *binds[2]={front,back},*peers[2]={peer_front,peer_back};
 for(unsigned i=0;i<2;i++){io->fd[i]=socket(AF_INET,SOCK_DGRAM,0);if(io->fd[i]<0)tn2_fail("socket");int bytes=4*1024*1024;if(setsockopt(io->fd[i],SOL_SOCKET,SO_RCVBUF,&bytes,sizeof(bytes)))tn2_fail("socket buffer");
  struct sockaddr_in a=tn2_address(binds[i]);if(bind(io->fd[i],(void*)&a,sizeof(a))||fcntl(io->fd[i],F_SETFL,O_NONBLOCK))tn2_fail("loopback bind");io->peers[i].address=tn2_address(peers[i]);}
}
static inline int tn2_io_receive(struct tn2_io *io,unsigned side,uint8_t *out,struct tn2_peer *peer){
 socklen_t length=sizeof(peer->address);ssize_t n=recvfrom(io->fd[side],out,TN2_DATAGRAM_MAX,0,(void*)&peer->address,&length);
 if(n<0){if(errno==EAGAIN||errno==EWOULDBLOCK)return 0;tn2_fail("recvfrom");}return (int)n;
}
static inline void tn2_io_send(struct tn2_io *io,unsigned side,const uint8_t *data,unsigned size,const struct tn2_peer *override){
 const struct tn2_peer *peer=override?override:&io->peers[side];if(sendto(io->fd[side],data,size,0,(void*)&peer->address,sizeof(peer->address))!=(ssize_t)size)tn2_fail("sendto");
}
static inline void tn2_io_close(struct tn2_io *io){close(io->fd[0]);close(io->fd[1]);}
#endif
#endif
"""

PATCHED_DPU_C = r"""/* TileNIC v2 sender: hybrid eth2 UDP + DPDK 100GbE + SSO eventdev + TN_CONTIG + staggered S3 stream & TTL aging. */
#include "tilenic_stage2_common.h"
#include "tilenic_stage2_dispatch.h"
struct frame;
struct score_job {struct frame *owner;unsigned tile;float score;uint64_t cpu_ns;};
struct frame {
 struct tn2_spec spec;struct tn_schedule schedule;struct tn2_peer host_peer;
 uint8_t rgb[256][768],seen[256],host_seen[256],acked[256],transmitted[32];
 float host_scores[256];unsigned collected,submitted,completed,initial_ranks,attempts_total;
 unsigned tile_for_rank[256],attempts[256];uint64_t retry_at[256],last_emit_ns[256];
 struct score_job jobs[256];unsigned stop,end_sent,end_acked,expired,end_kind;uint64_t end_retry;
 struct tn2_end end_body;
};
static struct family_model model;static _Atomic int stop_worker;
static struct frame frames[64];
static uint64_t committed_ages_ns[TN_QUEUE_IDS];
static uint64_t cpu_now(void){struct timespec t;if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))tn2_fail("thread clock");return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static int score_worker(void *unused){
 (void)unused;while(!stop_worker){struct score_job *j=tn2_dispatch_take();if(!j){sched_yield();continue;}struct frame *f=j->owner;uint64_t start=cpu_now();
  j->score=f->spec.host?f->host_scores[j->tile]:(f->spec.policy==7||f->spec.policy==8)?(float)tn_pixel(f->rgb[j->tile]):tn_scored(f->spec.policy)?family_score(&model,f->rgb[j->tile],j->tile):0;
  j->cpu_ns=cpu_now()-start;tn2_dispatch_complete(j);
 }return 0;
}
#ifndef TN_STAGE2_DPDK
static void *pthread_worker(void *p){score_worker(p);return NULL;}
#endif
static int rank_choice(struct frame *f,uint64_t now){
 if(f->stop||f->expired||f->end_sent)return -1;
 if(f->spec.mode){int retry=-1;unsigned flight=0;
  for(unsigned r=0;r<f->initial_ranks;r++)if(!f->acked[r]){flight++;if(f->retry_at[r]&&f->retry_at[r]<=now&&(retry<0||f->retry_at[r]<f->retry_at[retry]))retry=(int)r;}
  if(retry>=0)return retry;if(flight>=64)return -1;
 }
 return f->initial_ranks<256&&tn_choose(&f->schedule)>=0?(int)f->initial_ranks:-1;
}
static int queue_has(const struct tn_queue *q,unsigned frame){for(unsigned i=0;i<q->count;i++)if(q->entries[i].id/256==frame)return 1;return 0;}
int main(int argc,char **argv){
 setvbuf(stdout,NULL,_IONBF,0);
#ifdef TN_STAGE2_DPDK
 int consumed=rte_eal_init(argc,argv);if(consumed<0)return 2;argc-=consumed;argv+=consumed;
#endif
 struct tn2_options o=tn2_options(argc,argv);struct tn2_spec specs[64];unsigned count=tn2_read_specs(o.jobs,specs);
 if(tn_model_load(&model,o.model,o.sha,o.crc))tn2_fail("model SHA/CRC/header identity");
 struct tn2_io io;tn2_io_open(&io,0,o.front,o.back,o.peer_front,o.peer_back);struct tn_trace trace;uint64_t *rates;tn2_load_trace(&o,&trace,&rates);
 uint64_t sw_first_ns=0,sw_warm_ns=0;
#ifdef TN_STAGE2_DPDK
 tn2_io_handshake(&io,&sw_first_ns,&sw_warm_ns);
#endif
 for(unsigned i=0;i<count;i++){struct frame *f=&frames[i];f->spec=specs[i];if(tn_init(&f->schedule,f->spec.policy,(uint32_t)f->spec.seed?(uint32_t)f->spec.seed:1))tn2_fail("policy init");for(unsigned t=0;t<256;t++)f->jobs[t]=(struct score_job){f,t,0,0};}
 tn2_dispatch_init();
#ifdef TN_STAGE2_DPDK
 unsigned worker=rte_get_next_lcore(rte_lcore_id(),1,0);fprintf(stderr,"TN2_INIT launch scorer current=%u target=%u\n",rte_lcore_id(),worker);if(rte_eal_remote_launch(score_worker,NULL,worker))tn2_fail("eventdev worker launch");
#else
 pthread_t worker;if(pthread_create(&worker,NULL,pthread_worker,NULL))tn2_fail("CPU worker launch");
#endif
 printf("{\"ready\":true,\"role\":\"sender\",\"switch_first_rtt_ns\":%" PRIu64 ",\"switch_warm_median_rtt_ns\":%" PRIu64 "}\n",sw_first_ns,sw_warm_ns);
 unsigned base=0;uint64_t started=tn2_now(),coordinator_started=cpu_now(),reference_cpu_total=0;
 while(base<count){
  unsigned group=specs[base].queue_policy>=0?(o.stream_group?o.stream_group:4u):1u;
  if(base+group>count)tn2_fail("stream/episode group incomplete");
  struct tn_queue queue;unsigned cancellations=0,expired_ttl=0,committed_ages_n=0;
  if(group>1){
   if(tn_queue_init(&queue,(unsigned)specs[base].queue_policy,specs[base].capacity))tn2_fail("episode queue");
   for(unsigned i=base;i<base+group;i++)
    if(specs[i].episode!=specs[base].episode||specs[i].queue_policy!=specs[base].queue_policy||specs[i].capacity!=specs[base].capacity||specs[i].phase!=specs[base].phase||specs[i].mode)
     tn2_fail("episode metadata mismatch");
  }
  struct tn_trace_link link;tn_trace_link_init(&link,0);uint64_t origin=0;uint8_t packet[832];unsigned packet_size=0,packet_frame=0,packet_kind=0,packet_rank=0,packet_tile=0,packet_bits=0,packet_known=0;
  for(;;){uint64_t now=tn2_now();if(now-started>((uint64_t)count*(o.horizon+UINT64_C(10000000000))))tn2_fail("sender runtime horizon");
   for(unsigned side=0;side<2;side++)for(unsigned burst=0;burst<32;burst++){
    uint8_t data[832];struct tn2_peer peer;int size=tn2_io_receive(&io,side,data,&peer);if(!size)break;if(tn2_validate(data,(unsigned)size))tn2_fail("v2 packet validation");struct tn2_header *h=(void*)data;unsigned frame=ntohl(h->frame);if(frame>=count||!tn2_matches(h,&specs[frame]))tn2_fail("v2 job identity");
    struct frame *f=&frames[frame];unsigned tile=ntohs(h->tile),rank=ntohs(h->rank),attempt=ntohs(h->attempt);
    if(side==0){
     if(frame<base){
      if(frames[frame].end_acked&&h->kind==TN2_SUBMIT){struct tn2_header ready=tn2_head(&frames[frame].spec,TN2_READY,0,0,1,0);tn2_io_send(&io,0,(void*)&ready,32,&peer);}
      continue;
     }
     if(frame>=base+group)tn2_fail("input outside active episode");
     f->host_peer=peer;
     if(h->kind==TN2_SUBMIT){
      unsigned was_full=(f->collected==256);
      if(!f->seen[tile]){f->seen[tile]=1;memcpy(f->rgb[tile],h+1,768);f->collected++;}
      if(f->collected==256){struct tn2_header sub_ack=tn2_head(&f->spec,TN2_ACK,255,255,was_full?2:1,0);tn2_io_send(&io,0,(void*)&sub_ack,32,&peer);}
     }
     else if(h->kind==TN2_HOST_SCORE&&f->spec.host){if(!f->host_seen[tile]){f->host_seen[tile]=1;uint32_t bits;memcpy(&bits,h+1,4);bits=ntohl(bits);memcpy(&f->host_scores[tile],&bits,4);if(!isfinite(f->host_scores[tile]))tn2_fail("host nonfinite score");}}
     else tn2_fail("invalid front control");
    }else{
     if(frame<base)continue;
     tn2_record("feedback",now,frame,tile,rank,attempt,0,0,(unsigned)size+66,0,h->kind);
     if(h->kind==TN2_ACK||h->kind==TN2_NACK){
      if(!f->spec.mode||!attempt||rank>=f->initial_ranks||tile!=f->tile_for_rank[rank]||attempt>f->attempts[rank])tn2_fail("ACK identity");
      if(attempt==f->attempts[rank]){
       if(!f->last_emit_ns[rank])tn2_fail("feedback before attempt emission");
       if(h->kind==TN2_ACK){f->acked[rank]=1;f->retry_at[rank]=0;}
       else if(!f->acked[rank]){f->retry_at[rank]=f->last_emit_ns[rank]+TN_ARQ_RTT_NS;tn2_record("retry_ready",now,frame,tile,rank,attempt,0,0,0,f->retry_at[rank],TN2_NACK);}
      }
     }
     else if(h->kind==TN2_STOP)f->stop=1;
     else if(h->kind==TN2_END_ACK){if(!f->end_sent||memcmp(h+1,&f->end_body,40))tn2_fail("END_ACK mismatch");f->end_acked=1;}
     else tn2_fail("invalid feedback kind");
    }
   }
   if(!origin){
    unsigned ready_in=0;
    for(unsigned i=base;i<base+group;i++)ready_in+=(frames[i].collected==256);
    if(ready_in<group){sched_yield();continue;}
    origin=tn2_now();tn2_record("episode_start",origin,base,0,0,0,0,0,0,0,group);
    if(group>1){
     struct tn2_header oack=tn2_head(&frames[base].spec,TN2_ACK,254,254,1,0);
     tn2_io_send(&io,0,(void*)&oack,32,&frames[base].host_peer);
    }
   }
   now=tn2_now();uint64_t local=now-origin;
   for(unsigned i=base;i<base+group;i++){struct frame *f=&frames[i];
    uint64_t rel_ns=(group>1)?(uint64_t)(i-base)*o.stream_interval_ns:0;
    if(local<rel_ns)continue;
    if(local>=rel_ns+o.horizon)f->expired=1;
    if(f->collected!=256)continue;
    while(f->submitted<256){unsigned tile=f->schedule.permutation[f->submitted];if(f->spec.host&&!f->host_seen[tile])break;if(tn2_dispatch_submit(&f->jobs[tile]))break;f->submitted++;}
   }
   struct score_job *j;
   while((j=tn2_dispatch_done())){struct frame *f=j->owner;unsigned i=(unsigned)(f-frames);if(i<base||i>=base+group||j!=&f->jobs[j->tile]||tn_complete(&f->schedule,j->tile,j->score))tn2_fail("completion identity");f->completed++;uint32_t bits;memcpy(&bits,&j->score,4);now=tn2_now();tn2_record("score",now,i,j->tile,0,0,bits,1,0,0,j->cpu_ns);
    if(group>1&&!f->stop&&!f->expired){unsigned evicted;int admitted=tn_queue_admit(&queue,(i-base)*256+j->tile,j->score,now,now,&evicted);if(admitted<0)tn2_fail("queue admission");tn2_record(admitted?"queue_admit":"queue_tail",now,i,j->tile,0,0,bits,1,0,0,evicted==UINT_MAX?UINT64_MAX:evicted);}
   }
   if(group>1){
    uint64_t qnow=tn2_now();
    for(unsigned q=0;q<queue.count;){
     unsigned owner=base+queue.entries[q].id/256;
     unsigned qtile=queue.entries[q].id%256;
     if(frames[owner].stop||frames[owner].expired){
      tn2_record("queue_cancel",qnow,owner,qtile,0,0,0,0,0,0,0);
      queue.entries[q]=queue.entries[--queue.count];cancellations++;
     } else if(o.ttl_ns>0&&qnow>queue.entries[q].ready_ns&&(qnow-queue.entries[q].ready_ns)>o.ttl_ns){
      tn2_record("queue_ttl",qnow,owner,qtile,0,0,0,0,0,0,qnow-queue.entries[q].ready_ns);
      queue.entries[q]=queue.entries[--queue.count];expired_ttl++;
     } else q++;
    }
    if(queue.offered!=queue.admitted+queue.tail_drop_count||queue.count+cancellations+expired_ttl+queue.committed+queue.pushout_evict_count!=queue.admitted)tn2_fail("queue mass balance");
   }
   now=tn2_now();local=now-origin;
   if(packet_size){if(local<link.deadline_ns){sched_yield();continue;}
    tn2_io_send(&io,1,packet,packet_size,NULL);uint64_t emitted=tn2_now();if(tn_trace_finish(&link,emitted-origin))tn2_fail("premature TX");struct frame *f=&frames[packet_frame];
    if(packet_kind==TN2_DATA){f->last_emit_ns[packet_rank]=emitted;f->retry_at[packet_rank]=0;f->transmitted[packet_tile/8]|=(uint8_t)(1u<<(packet_tile%8));f->attempts_total++;}
    else {f->end_sent=1;f->end_retry=emitted+TN_ARQ_RTT_NS;}
    tn2_record("emit",emitted,packet_frame,packet_tile,packet_rank,ntohs(((struct tn2_header*)packet)->attempt),packet_bits,packet_known,packet_size+66,origin+link.deadline_ns,packet_kind);packet_size=0;
   }
   unsigned verified=0;for(unsigned i=base;i<base+group;i++)verified+=frames[i].end_acked&&frames[i].completed==256;
   if(verified==group){
    for(unsigned i=base;i<base+group;i++){struct frame *f=&frames[i];uint64_t began=tn2_now(),reference_cpu_begin=cpu_now();
     for(unsigned tile=0;tile<256;tile++){float reference=(f->spec.policy==7||f->spec.policy==8)?(float)tn_pixel(f->rgb[tile]):tn_scored(f->spec.policy)?family_score(&model,f->rgb[tile],tile):0;if(memcmp(&reference,&f->jobs[tile].score,4))tn2_fail("mandatory 256 reference score bits");}
     uint64_t ref_cpu=cpu_now()-reference_cpu_begin;reference_cpu_total+=ref_cpu;tn2_record("reference",tn2_now(),i,0,0,0,0,0,0,tn2_now()-began,ref_cpu);
     struct tn2_header ready=tn2_head(&f->spec,TN2_READY,0,0,1,0);tn2_io_send(&io,0,(void*)&ready,32,&f->host_peer);
#ifdef TN_STAGE2_DPDK
     if(group>1&&((i-base)&3u)==3u)rte_delay_us_sleep(30);
#endif
    }
    if(group>1){
     uint64_t age_sum=0,age_p95=0,age_max=0;
     if(committed_ages_n>0){
      qsort(committed_ages_ns,committed_ages_n,sizeof(uint64_t),tn2_cmp_u64);
      for(unsigned a=0;a<committed_ages_n;a++)age_sum+=committed_ages_ns[a];
      age_p95=committed_ages_ns[(committed_ages_n*95u)/100u<committed_ages_n?(committed_ages_n*95u)/100u:(committed_ages_n-1u)];
      age_max=committed_ages_ns[committed_ages_n-1u];
     }
     uint64_t age_mean=committed_ages_n?(age_sum/committed_ages_n):0;
     printf("{\"type\":\"queue_summary\",\"episode\":%u,\"offered\":%" PRIu64 ",\"admitted\":%" PRIu64 ",\"tail\":%" PRIu64 ",\"pushout\":%" PRIu64 ",\"committed\":%" PRIu64 ",\"cancelled\":%u,\"expired_ttl\":%u,\"age_mean_ns\":%" PRIu64 ",\"age_p95_ns\":%" PRIu64 ",\"age_max_ns\":%" PRIu64 "}\n",
            specs[base].episode,queue.offered,queue.admitted,queue.tail_drop_count,queue.pushout_evict_count,queue.committed,cancellations,expired_ttl,age_mean,age_p95,age_max);
    }
    break;
   }
   int chosen=-1;unsigned kind=TN2_DATA,rank=0,tile=0,attempt=0;
   for(unsigned i=base;i<base+group;i++){struct frame *f=&frames[i];if(f->end_acked)continue;
    uint64_t rel_ns=(group>1)?(uint64_t)(i-base)*o.stream_interval_ns:0;
    if(local<rel_ns)continue;
    unsigned all_acked=f->initial_ranks==256;for(unsigned r=0;r<f->initial_ranks;r++)if(f->spec.mode&&!f->acked[r])all_acked=0;
    int finished=f->stop||f->expired||(f->completed==256&&(group>1?!queue_has(&queue,i-base):(f->initial_ranks==256&&(!f->spec.mode||all_acked))));
    if(finished&&(!f->end_sent||now>=f->end_retry)){chosen=(int)i;kind=f->end_sent?f->end_kind:(f->expired?TN2_EXPIRED:TN2_END);break;}
   }
   if(chosen<0&&group>1){
    int id=tn_queue_peek(&queue);
    if(id>=0){
     now=tn2_now();
     for(unsigned q=0;q<queue.count;q++)if(queue.entries[q].id==(unsigned)id){
      uint64_t rns=queue.entries[q].ready_ns;
      if(committed_ages_n<TN_QUEUE_IDS)committed_ages_ns[committed_ages_n++]=now>rns?now-rns:0;
      break;
     }
     chosen=(int)(base+(unsigned)id/256);tile=(unsigned)id%256;rank=frames[chosen].initial_ranks;
     if(tn_queue_commit(&queue,(unsigned)id))tn2_fail("queue commitment");
    }
   }
   if(chosen<0&&group==1){struct frame *f=&frames[base];int r=rank_choice(f,now);if(r>=0){chosen=(int)base;rank=(unsigned)r;tile=rank<f->initial_ranks?f->tile_for_rank[rank]:(unsigned)tn_choose(&f->schedule);}}
   if(chosen<0){sched_yield();continue;}struct frame *f=&frames[chosen];struct tn2_header h;
   if(kind==TN2_DATA){if(rank==f->initial_ranks){if(group==1&&tn_commit(&f->schedule,tile))tn2_fail("scheduler commitment");f->tile_for_rank[rank]=tile;f->initial_ranks++;}if(f->attempts[rank]>=65535)tn2_fail("attempt overflow");attempt=++f->attempts[rank];packet_known=f->schedule.completed[tile];packet_bits=0;if(packet_known)memcpy(&packet_bits,&f->schedule.scores[tile],4);h=tn2_head(&f->spec,kind,tile,rank,attempt,768);memcpy(packet+32,f->rgb[tile],768);packet_size=800;}
   else {if(!f->end_sent){f->end_kind=kind;memcpy(f->end_body.transmitted,f->transmitted,32);f->end_body.data_attempts=htonl(f->attempts_total);f->end_body.ranks=htons((uint16_t)f->initial_ranks);f->end_body.reason=htons((uint16_t)(f->stop?1:f->expired?2:0));}h=tn2_head(&f->spec,kind,0,f->initial_ranks,1,40);memcpy(packet+32,&f->end_body,40);packet_size=72;packet_known=packet_bits=0;}
   memcpy(packet,&h,32);now=tn2_now();trace.phase_ns=f->spec.phase;if(tn_trace_commit(&link,&trace,now-origin,packet_size+66))tn2_fail("dynamic serialization commit");packet_frame=(unsigned)chosen;packet_kind=kind;packet_rank=rank;packet_tile=tile;
   tn2_record("commit",now,(unsigned)chosen,tile,rank,ntohs(h.attempt),packet_bits,packet_known,packet_size+66,origin+link.deadline_ns,kind);
  }
  tn2_flush_events();base+=group;
 }
 stop_worker=1;
#ifdef TN_STAGE2_DPDK
 rte_eal_mp_wait_lcore();
#else
 if(pthread_join(worker,NULL))tn2_fail("worker join");
#endif
 uint64_t coordinator_cpu=cpu_now()-coordinator_started;if(coordinator_cpu<reference_cpu_total)tn2_fail("CPU accounting");printf("{\"type\":\"cpu_summary\",\"coordinator_total_cpu_ns\":%" PRIu64 ",\"coordinator_pipeline_cpu_ns\":%" PRIu64 ",\"reference_cpu_ns\":%" PRIu64 "}\n",coordinator_cpu,coordinator_cpu-reference_cpu_total,reference_cpu_total);
 tn2_dispatch_close();tn2_io_close(&io);family_free(&model);free(rates);puts("{\"complete\":true}");
#ifdef TN_STAGE2_DPDK
 if(rte_eal_cleanup())return 2;
#endif
 return 0;
}
"""

PATCHED_RELAY_C = r"""/* Relay receiver-boundary GE + optional deterministic reverse STOP drop. */
#include "tilenic_stage2_common.h"
#include "tilenic_stage2_dispatch.h"
struct relay_job {uint8_t bytes[832];unsigned size,side,lost;} __attribute__((aligned(8)));
_Static_assert(_Alignof(struct relay_job)>=8 && sizeof(struct relay_job)%8==0,"SSO task pointers require 8-byte stride/alignment");
static struct relay_job jobs[256];static _Atomic int relay_stop;
static int relay_worker(void *unused){(void)unused;while(!relay_stop){struct relay_job *j=tn2_dispatch_take();if(!j){sched_yield();continue;}if((uintptr_t)j<(uintptr_t)jobs||(uintptr_t)j>=(uintptr_t)(jobs+256)||((uintptr_t)j-(uintptr_t)jobs)%sizeof(*j))tn2_fail("SSO relay pointer identity");if(tn2_validate(j->bytes,j->size)){fprintf(stderr,"SSO_RELAY_BAD index=%zu size=%u magic=%02x%02x%02x%02x version=%u kind=%u\n",(size_t)(j-jobs),j->size,j->bytes[0],j->bytes[1],j->bytes[2],j->bytes[3],j->bytes[4],j->bytes[5]);tn2_fail("SSO relay validation");}tn2_dispatch_complete(j);}return 0;}
#ifndef TN_STAGE2_DPDK
static void *pthread_relay(void *p){relay_worker(p);return NULL;}
#endif
int main(int argc,char **argv){
 setvbuf(stdout,NULL,_IONBF,0);fprintf(stderr,"TN2_RELAY_LAYOUT size=%zu align=%zu\n",sizeof(struct relay_job),(size_t)_Alignof(struct relay_job));
#ifdef TN_STAGE2_DPDK
 int consumed=rte_eal_init(argc,argv);if(consumed<0)return 2;argc-=consumed;argv+=consumed;
#endif
 struct tn2_options o=tn2_options(argc,argv);struct tn2_spec specs[64];unsigned count=tn2_read_specs(o.jobs,specs);
 struct tn_ge ge[64];for(unsigned i=0;i<count;i++)if(tn_ge_init(&ge[i],specs[i].seed,specs[i].cluster,specs[i].percent))tn2_fail("GE config");
 struct tn2_io io;tn2_io_open(&io,1,o.front,o.back,o.peer_front,o.peer_back);tn2_dispatch_init();
#ifdef TN_STAGE2_DPDK
 unsigned core=rte_get_next_lcore(rte_lcore_id(),1,0);fprintf(stderr,"TN2_INIT launch relay current=%u target=%u\n",rte_lcore_id(),core);if(rte_eal_remote_launch(relay_worker,NULL,core))tn2_fail("relay worker");fprintf(stderr,"TN2_INIT relay worker launched\n");
#else
 pthread_t worker;if(pthread_create(&worker,NULL,pthread_relay,NULL))tn2_fail("relay worker");fprintf(stderr,"TN2_INIT relay worker launched\n");
#endif
 struct relay_job deferred[64];uint8_t have_deferred[64]={0};unsigned frame_flight[64]={0};struct relay_job *free_jobs[256];unsigned free_n=256,flight=0,terminals=0;uint8_t seen_end_ack[64]={0};for(unsigned i=0;i<256;i++)free_jobs[i]=jobs+i;
 uint64_t began=tn2_now(),quiet_until=0;puts("{\"ready\":true,\"role\":\"relay\"}");
 for(;;){uint64_t now=tn2_now();if(now-began>(uint64_t)count*(o.horizon+UINT64_C(10000000000)))tn2_fail("relay horizon");
  struct relay_job *j;while((j=tn2_dispatch_done())){struct tn2_header *h=(void*)j->bytes;unsigned frame=ntohl(h->frame);
   if(!j->lost){tn2_io_send(&io,1-j->side,j->bytes,j->size,NULL);if(j->side==0&&h->kind==TN2_END_ACK){if(!seen_end_ack[frame]){seen_end_ack[frame]=1;terminals++;}quiet_until=tn2_now()+UINT64_C(100000000);}}
   free_jobs[free_n++]=j;flight--;frame_flight[frame]--;
  }
  for(unsigned f=0;f<count;f++)if(have_deferred[f]&&!frame_flight[f]&&free_n){struct relay_job *job=free_jobs[--free_n];*job=deferred[f];have_deferred[f]=0;if(tn2_dispatch_submit(job))tn2_fail("END dispatch");flight++;frame_flight[f]++;}
  if(terminals==count&&!flight&&now>=quiet_until)break;
  for(unsigned side=0;side<2;side++)for(unsigned b=0;b<32&&free_n;b++){
   struct relay_job *job=free_jobs[free_n-1];struct tn2_peer peer;int size=tn2_io_receive(&io,side,job->bytes,&peer);if(!size)break;
   if(tn2_validate(job->bytes,(unsigned)size))tn2_fail("relay v2 malformed");struct tn2_header *h=(void*)job->bytes;unsigned f=ntohl(h->frame);if(f>=count||!tn2_matches(h,&specs[f]))tn2_fail("relay frame identity");
   if((side==0&&h->kind!=TN2_STOP&&h->kind!=TN2_END_ACK)||(side==1&&h->kind!=TN2_DATA&&h->kind!=TN2_END&&h->kind!=TN2_EXPIRED))tn2_fail("relay direction/kind");
   job->size=(unsigned)size;job->side=side;job->lost=0;
   if(side==0&&h->kind==TN2_STOP&&o.rev_stop_loss_pct>0){
    unsigned attempt=ntohs(h->attempt);
    uint64_t draw=tn_mix64(o.rev_stop_seed^specs[f].cluster^((uint64_t)f<<16)^attempt);
    unsigned drop=(unsigned)tn_probability(draw,o.rev_stop_loss_pct,100);
    job->lost=drop;
    tn2_record("rev_stop",tn2_now(),f,0,0,attempt,0,(unsigned)!drop,98,0,drop);
   }
   if(side==1&&h->kind==TN2_DATA){unsigned rank=ntohs(h->rank),attempt=ntohs(h->attempt);int lost=tn_ge_next(&ge[f],rank,attempt);if(lost<0)tn2_fail("GE attempt sequence");job->lost=(unsigned)lost;
    uint64_t received_ns=tn2_now();tn2_record("ge_receive",received_ns,f,ntohs(h->tile),rank,attempt,0,(unsigned)!lost,(unsigned)size+66,0,(unsigned)lost);
    if(specs[f].mode){
     struct tn2_header ack=*h;ack.kind=(uint8_t)(lost?TN2_NACK:TN2_ACK);ack.flags|=(uint8_t)(lost?TN2_RX_DROP:0);ack.payload_bytes=0;
     tn2_io_send(&io,1,(void*)&ack,32,NULL);
     tn2_record("arq_feedback",tn2_now(),f,ntohs(h->tile),rank,attempt,0,0,98,received_ns,ack.kind);
    }
   }
   if(side==1&&(h->kind==TN2_END||h->kind==TN2_EXPIRED)&&frame_flight[f]){if(have_deferred[f]&&(deferred[f].size!=job->size||memcmp(deferred[f].bytes,job->bytes,job->size)))tn2_fail("changed deferred END");deferred[f]=*job;have_deferred[f]=1;continue;}
   free_n--;if(tn2_dispatch_submit(job))tn2_fail("relay dispatch full");flight++;frame_flight[f]++;
  }
  sched_yield();
 }
 relay_stop=1;
#ifdef TN_STAGE2_DPDK
 rte_eal_mp_wait_lcore();
#else
 if(pthread_join(worker,NULL))tn2_fail("relay worker join");
#endif
 tn2_dispatch_close();tn2_flush_events();tn2_io_close(&io);puts("{\"complete\":true}");
#ifdef TN_STAGE2_DPDK
 if(rte_eal_cleanup())return 2;
#endif
 return 0;
}
"""

LIFECYCLE_B2_PY = r"""#!/usr/bin/env python3
# Scoped zero-SDP DPU lifecycle: leases ONLY 0002:04:00.0 (SSO) & 0002:02:00.0 (eth0), leaving compin-sdp-echo.service untouched.
import json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
if not __debug__:
 raise RuntimeError('Device verification requires assertions; do not use Python -O or -OO')
ROOT=Path(sys.argv[2]);NODE=int(sys.argv[3]);PCI=Path('/sys/bus/pci/devices')
NIC='0002:02:00.0';SSO='0002:04:00.0'
POOL=Path('/run/compin-b2-'+ROOT.name+'-2m');HP=Path('/sys/kernel/mm/hugepages/hugepages-2048kB')
STATE=ROOT/'lifecycle.json';child=None

def cmd(*a):return subprocess.check_output(a,text=True,stderr=subprocess.STDOUT,timeout=40).strip()
def driver(n):return (PCI/n/'driver').resolve().name if (PCI/n/'driver').exists() else None
def cfg_fec(txt):return next((x.split(':',1)[1].lower().split() for x in txt.splitlines() if x.startswith('Configured FEC encodings:')),[])
def snap():
 names=[NIC,SSO,'0002:0f:00.2','0002:03:00.0']
 link=lambda:[x for x in json.loads(cmd('ip','-j','addr','show','eth0')) if x.get('ifname')=='eth0'] if Path('/sys/class/net/eth0').exists() else []
 return dict(
  boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
  drivers={n:driver(n) for n in names},
  overrides={n:(PCI/n/'driver_override').read_text().strip() for n in names},
  eth0=link(),
  fec=cmd('ethtool','--show-fec','eth0') if Path('/sys/class/net/eth0').exists() else '',
  huge={p.name:{k:int((p/k).read_text()) for k in ['nr_hugepages','free_hugepages','resv_hugepages']} for p in HP.parent.iterdir()},
  vfs={p.name:(p/'sriov_numvfs').read_text().strip() for p in PCI.iterdir() if (p/'sriov_numvfs').exists()},
  sso_quota={n:(PCI/n/'limits/ssow').read_text().strip() for n in [SSO,'0002:05:00.0','0002:06:00.0']},
  allocation=Path('/sys/kernel/debug/octeontx2/rsrc_alloc').read_text(),
  echo=cmd('systemctl','show','compin-sdp-echo.service','-p','ActiveState','-p','SubState'),
 )
def save(s):STATE.write_text(json.dumps(s,indent=2)+'\n')
def bind(n,d):
 p=PCI/n
 if driver(n):(p/'driver/unbind').write_text(n)
 (p/'driver_override').write_text(d or '\n')
 if d:Path('/sys/bus/pci/drivers/'+d+'/bind').write_text(n)
def stop(signum,frame):
 if child and child.poll() is None:child.terminate()
 else:raise InterruptedError('stage stopped before application')
def restore(s):
 if s.get('restored'):return
 assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==s['before']['boot']
 for n in reversed(s['bound']):
  tgt=s['before']['drivers'][n] if s['before']['drivers'][n]!='vfio-pci' else None
  cur=driver(n)
  assert cur in (None,'vfio-pci',tgt),(n,cur,tgt)
  if cur!=tgt:bind(n,tgt)
  (PCI/n/'driver_override').write_text('\n' if s['before']['overrides'][n] in ('','(null)') else s['before']['overrides'][n])
 if NIC in s['bound']:
  for _ in range(100):
   if Path('/sys/class/net/eth0').exists():break
   time.sleep(0.1)
  assert Path('/sys/class/net/eth0').exists(),'eth0 missing after bind'
  old=s['before']['eth0'][0]
  cmd('ip','link','set','eth0','down')
  cmd('ip','link','set','eth0','address',old['address'])
  cmd('ip','link','set','eth0','mtu',str(old['mtu']))
  fec=cfg_fec(s['before']['fec'])
  if fec:cmd('ethtool','--set-fec','eth0','encoding',*fec)
  cmd('ip','link','set','eth0','up' if 'UP' in old['flags'] else 'down')
 if POOL.is_mount():
  assert not list(POOL.iterdir()),'Retain unexpected hugepage files for inspection'
  cmd('umount',str(POOL))
 if POOL.exists():POOL.rmdir()
 if s.get('pool_allocated'):
  target_hp=s['before']['huge'][HP.name]['nr_hugepages']
  hp_dead=time.monotonic()+5.0
  while True:
   (HP/'nr_hugepages').write_text(str(target_hp))
   cur_hp=int((HP/'nr_hugepages').read_text())
   if cur_hp==target_hp or time.monotonic()>=hp_dead:break
   time.sleep(0.1)
  assert int((HP/'nr_hugepages').read_text())==target_hp,('nr_hugepages',int((HP/'nr_hugepages').read_text()),target_hp)
  s['pool_allocated']=False;save(s)
 time.sleep(1.0)
 conv_dead=time.monotonic()+30.0
 after=None;errs=[]
 while True:
  after=snap();errs=[]
  for k in ['drivers','overrides','huge','vfs','sso_quota','allocation','echo']:
   if after[k]!=s['before'][k]:errs.append((k,after[k],s['before'][k]))
  if not after.get('eth0'):
   errs.append(('eth0_missing',after.get('eth0')))
  else:
   cur_e=after['eth0'][0];old_e=s['before']['eth0'][0]
   for key in ['address','mtu']:
    if cur_e[key]!=old_e[key]:errs.append((key,cur_e[key],old_e[key]))
   if ('UP' in cur_e['flags'])!=('UP' in old_e['flags']):errs.append(('UP',cur_e['flags'],old_e['flags']))
   if ('LOWER_UP' in cur_e['flags'])!=('LOWER_UP' in old_e['flags']):errs.append(('LOWER_UP',cur_e['flags'],old_e['flags']))
  if cfg_fec(after['fec'])!=cfg_fec(s['before']['fec']):errs.append(('fec',after['fec'],s['before']['fec']))
  if not errs or time.monotonic()>=conv_dead:break
  time.sleep(0.5)
 s['after']=after
 if errs:
  s['restore_error']=repr(errs);save(s)
  raise AssertionError(('baseline mismatch',errs))
 s.pop('restore_error',None);s['restored']=True;save(s)

assert os.geteuid()==0 and cmd('hostname')==('DPU2' if NODE==53 else 'DPU1')
if sys.argv[1]=='inspect':
 print(json.dumps(snap(),indent=2));sys.exit()
if sys.argv[1]=='restore':
 s=json.loads(STATE.read_text());assert not s.get('pid') or not Path('/proc/'+str(s['pid'])).exists()
 try:restore(s)
 except BaseException:s['restore_error']=traceback.format_exc();save(s);raise
 sys.exit()
assert not STATE.exists()
s=dict(before=snap(),bound=[],pool_allocated=False,restored=False);save(s)
assert s['before']['drivers'][NIC]=='octeontx2-nicpf' and s['before']['drivers'][SSO] is None
assert all(a['scope']=='link' for a in s['before']['eth0'][0]['addr_info'])
assert not POOL.is_mount() and (not POOL.exists() or not list(POOL.iterdir())) and s['before']['huge'][HP.name]['nr_hugepages']==0
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  for f in (p/'fd').iterdir():
   target=str(f.resolve())
   if target.startswith('/dev/vfio/') and target!='/dev/vfio/vfio':
    assert NODE==53 and (p/'comm').read_text().strip()=='sdp_udp_echo_se' and any(line.endswith(':/system.slice/compin-sdp-echo.service') for line in (p/'cgroup').read_text().splitlines()),('unexpected VFIO owner',p.name)
 except FileNotFoundError:continue
 except PermissionError as exc:raise RuntimeError('Cannot establish VFIO ownership for PID '+p.name) from exc
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
try:
 assert driver(SSO) is None
 POOL.mkdir(exist_ok=True);cmd('mount','-t','hugetlbfs','-o','pagesize=2M,mode=0700','none',str(POOL))
 s['pages']=128;s['pool_allocated']=True;save(s);(HP/'nr_hugepages').write_text(str(s['pages']));assert int((HP/'free_hugepages').read_text())==s['pages']
 cmd('ip','link','set','eth0','down')
 for n in [SSO,NIC]:
  s['bound'].append(n);save(s);bind(n,'vfio-pci');assert sorted(x.name for x in (PCI/n/'iommu_group/devices').iterdir())==[n]
 config=json.loads((ROOT/'native-config.json').read_text())
 env=dict(os.environ,TILE_LEGACY_MSIX='1')
 app='tilenic_stage2_dpu' if NODE==53 else 'tilenic_stage2_relay'
 my_ip='192.168.0.'+str(NODE)+':23992'
 peer_front='192.168.0.2:0' if NODE==53 else '192.168.0.2:23993'
 args=[str(ROOT/'source/build'/app),'-l','14,15','--main-lcore=14','-a',NIC,'-a',SSO+',single_ws=1,tim_rings_lmt=1','--file-prefix='+ROOT.name,'--huge-dir='+str(POOL),'--iova-mode=va','--socket-mem=64','--huge-unlink','--no-telemetry','--','--jobs',str(ROOT/'jobs.txt'),'--front',my_ip,'--back','127.0.0.1:2','--peer-front',peer_front,'--peer-back','127.0.0.1:4']
 hms=int(config.get('horizon_ms') or 60000)
 args+=['--horizon-ms',str(hms)]
 if NODE==53:
  args+=['--model',str(ROOT/'model.bin'),'--sha',config['model']['sha256'],'--crc',config['model']['crc32']]
  args+=['--trace',str(ROOT/'trace.txt')] if config.get('trace') else ['--rate',str(config['rate_bps'])]
  if config.get('stream_group',0)>1:
   args+=['--stream-group',str(config['stream_group']),'--stream-interval-ms',str(config['stream_interval_ms'])]
   if config.get('ttl_ms',0)>0:
    args+=['--ttl-ms',str(config['ttl_ms'])]
 else:
  args+=['--rate','500000']
  if config.get('rev_stop_loss_pct',0)>0:
   args+=['--rev-stop-loss-pct',str(config['rev_stop_loss_pct']),'--rev-stop-seed',str(config['rev_stop_seed'])]
 s['command']=args;save(s)
 with (ROOT/'native.log').open('w') as log:
  child=subprocess.Popen(args,env=env,stdout=log,stderr=subprocess.STDOUT);s['pid']=child.pid;save(s);s['exit_code']=child.wait()
 assert s['exit_code']==0,('application failed',s['exit_code'])
finally:
 signal.signal(signal.SIGTERM,signal.SIG_IGN)
 if child and child.poll() is None:
  child.terminate()
  try:child.wait(8)
  except subprocess.TimeoutExpired:child.kill();child.wait()
 s.pop('pid',None);save(s)
 try:restore(s)
 except BaseException:s['restore_error']=traceback.format_exc();save(s);raise
"""


# ---------------------------------------------------------------------------
# Host receiver supporting both Fire (3ch) and Obstacle (4ch MaskAdapter)
# ---------------------------------------------------------------------------

class B2Receiver(Stage2Receiver):
    def __init__(self, cases, images, predict, bind, relay, idempotent_stop_interval_ns=0, max_stop_attempts=16):
        super().__init__(cases, images, predict, bind, relay)
        self.idempotent_stop_interval_ns = int(idempotent_stop_interval_ns)
        self.max_stop_attempts = int(max_stop_attempts)
        if self.idempotent_stop_interval_ns > 0:
            self.sock.settimeout(0.002)
        for s in self.states.values():
            s['stop_attempts'] = 0
            s['stop_last_sent_ns'] = None

    def receive(self):
        while not self.stop:
            try:
                raw, peer = self.sock.recvfrom(2048)
                got = True
            except socket.timeout:
                got = False
            with self.cv:
                if got:
                    require(peer == self.relay, f'receiver unexpected peer: {peer}')
                    self.accept(raw, time.monotonic_ns())
                    self.cv.notify_all()
                if self.idempotent_stop_interval_ns > 0:
                    now = time.monotonic_ns()
                    for s in self.states.values():
                        if (s['alarm'] and not s['closed'] and s['end_body'] is None
                                and 0 < s['stop_attempts'] < self.max_stop_attempts
                                and s['stop_last_sent_ns'] is not None
                                and now - s['stop_last_sent_ns'] >= self.idempotent_stop_interval_ns):
                            s['stop_attempts'] += 1
                            h = header(s['case'], STOP, attempt=s['stop_attempts'])
                            self.sock.sendto(encode(h, b''), self.relay)
                            s['stop_last_sent_ns'] = time.monotonic_ns()

    def infer(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.stop or self.candidate() is not None or any(
                    s['end_body'] is not None and s['alarm'] and not s['closed'] for s in self.states.values()))
                if self.stop:
                    return
                for s in self.states.values():
                    if s['end_body'] is not None and s['alarm'] and not s['closed']:
                        s['closed'] = True
                        self.send_end_ack(s)
                s = self.candidate()
                if s is None:
                    continue
                rgb = s['canvas'].copy()
                mask = s['mask'].copy()
                version = s['version']
                ids = [d['tile'] for d in s['deliveries']]
                snapshot_ns = time.monotonic_ns()
            channels = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
            if s['case']['task'] == 2:
                channels = np.concatenate((channels, mask[None]), axis=0)
            started = time.monotonic_ns()
            probability = float(self.predict(channels, s['case']))
            finished = time.monotonic_ns()
            require(math.isfinite(probability) and 0 <= probability <= 1, 'invalid probability')
            with self.cv:
                s['history'].append(dict(
                    tile_ids=ids,
                    channels=channels.shape[0],
                    canvas_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                    mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                    snapshot_ns=snapshot_ns,
                    started_ns=started,
                    finished_ns=finished,
                    probability=probability,
                ))
                s['evaluated'] = version
                if probability > ALARM_THRESHOLD and not s['alarm']:
                    s['alarm'] = True
                    s['warning_ns'] = finished
                    s['stop_attempts'] = 1
                    h = header(s['case'], STOP, attempt=1)
                    self.sock.sendto(encode(h, b''), self.relay)
                    now_s = time.monotonic_ns()
                    s['stop_sent_ns'] = now_s
                    s['stop_last_sent_ns'] = now_s
                if s['end_body'] is not None and (s['alarm'] or s['evaluated'] == s['version']):
                    s['closed'] = True
                    self.send_end_ack(s)


# ---------------------------------------------------------------------------
# Utilities, SSH helpers, statistical tests, and dataset loaders
# ---------------------------------------------------------------------------

def log_progress(**kw):
    print(json.dumps(kw), flush=True)


def extract_coordinator_c() -> str:
    import ast
    src = (REPO_ROOT / 'scripts/run_tilenic_stage3_supplement.py').read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == 'COORDINATOR':
                    val = ast.literal_eval(node.value)
                    if isinstance(val, str):
                        return val
    raise RuntimeError('COORDINATOR string not found')


def build_host_libs(work: Path):
    fam_so = work / 'family.so'
    subprocess.run(
        ['cc', '-O3', '-std=c11', '-ffp-contract=off', '-fPIC', '-shared',
         '-I', str(REPO_ROOT / 'src'),
         str(REPO_ROOT / 'src/scorer_family.c'), str(REPO_ROOT / 'src/scorer_family_api.c'),
         '-lm', '-o', str(fam_so)],
        check=True,
    )
    coord_c = work / 'coordinator.c'
    coord_c.write_text('#define _POSIX_C_SOURCE 200809L\n' + extract_coordinator_c() + '\n')
    coord_so = work / 'coordinator.so'
    subprocess.run(
        ['cc', '-O3', '-std=c11', '-ffp-contract=off', '-fPIC', '-shared',
         str(coord_c), '-lm', '-o', str(coord_so)],
        check=True,
    )
    fam = ctypes.CDLL(str(fam_so))
    fam.family_open.argtypes = [ctypes.c_char_p]
    fam.family_open.restype = ctypes.c_void_p
    fam.family_close.argtypes = [ctypes.c_void_p]
    fam.family_batch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint]

    coord = ctypes.CDLL(str(coord_so))
    coord.contig.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_void_p]
    return fam, coord


def score_frame_x86(fam_lib, model_path: Path, image) -> 'np.ndarray':
    handle = fam_lib.family_open(str(model_path).encode())
    require(bool(handle), 'host family_open failed')
    tiles = np.ascontiguousarray(image.reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 768))
    ids = np.arange(256, dtype=np.uint32)
    scores = np.empty(256, np.float32)
    try:
        fam_lib.family_batch(handle, tiles.ctypes.data, ids.ctypes.data, scores.ctypes.data, 256)
    finally:
        fam_lib.family_close(handle)
    require(np.isfinite(scores).all(), 'nonfinite x86 score')
    return scores


def contig_order_x86(coord_lib, scores, gamma=0.0, beta=0.5):
    s = np.ascontiguousarray(scores, dtype=np.float32)
    out = np.empty(256, np.uint32)
    coord_lib.contig(s.ctypes.data, gamma, beta, out.ctypes.data)
    res = out.tolist()
    require(set(res) == set(range(256)), 'invalid contig order')
    return res


def ssh_connect(node: int, password: str):
    import paramiko
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(f'192.168.0.{node}', username='admin', password=password,
                timeout=20, allow_agent=False, look_for_keys=False)
    return cli


def ssh_run(cli, cmd: str, password: str = None, sudo: bool = False, timeout_s: float = 120.0):
    full = ('sudo -S -p "" ' + cmd) if sudo else cmd
    stdin, stdout, stderr = cli.exec_command(full, timeout=20)
    if sudo:
        stdin.write(password + '\n')
        stdin.flush()
    stdin.channel.shutdown_write()
    ch = stdout.channel
    out_c, err_c = [], []
    dead = time.monotonic() + timeout_s
    while True:
        while ch.recv_ready():
            out_c.append(ch.recv(65536).decode(errors='replace'))
        while ch.recv_stderr_ready():
            err_c.append(ch.recv_stderr(65536).decode(errors='replace'))
        if ch.exit_status_ready():
            break
        if time.monotonic() > dead:
            ch.close()
            raise TimeoutError(f'SSH command timed out after {timeout_s}s: {cmd}')
        time.sleep(0.05)
    while ch.recv_ready():
        out_c.append(ch.recv(65536).decode(errors='replace'))
    while ch.recv_stderr_ready():
        err_c.append(ch.recv_stderr(65536).decode(errors='replace'))
    rc = ch.recv_exit_status()
    out, err = ''.join(out_c), ''.join(err_c)
    if rc != 0:
        raise RuntimeError(f'SSH cmd failed rc={rc}: {cmd}\nSTDOUT:{out[-2000:]}\nSTDERR:{err[-2000:]}')
    return out, err


def cfg_fec_tokens(txt: str):
    for line in (txt or '').splitlines():
        if line.startswith('Configured FEC encodings:'):
            return line.split(':', 1)[1].strip().lower().split()
    return []


def find_or_fetch_dronet_zip(work: Path) -> Path:
    tmp_cache = Path('/tmp/Dataset_PULP_Dronet_v3.zip')
    candidates = [
        tmp_cache,
        Path('/dev/shm/compin-obstacle-model-selection-20261021/Dataset_PULP_Dronet_v3.zip'),
        DATA_ROOT / 'results/issue-24/artifacts/obstacle-model-selection-20261021/Dataset_PULP_Dronet_v3.zip',
    ]
    for c in candidates:
        if c.is_file() and sha(c) == DRONET_ZIP_SHA256:
            return c
    for base in (Path('/dev/shm'), Path.home()):
        if not base.exists():
            continue
        for p in base.rglob('Dataset_PULP_Dronet_v3.zip'):
            if p.is_file() and sha(p) == DRONET_ZIP_SHA256:
                return p
    dest = work / 'Dataset_PULP_Dronet_v3.zip'
    subprocess.run(
        ['compin-data', 'minio', 'get',
         'datasets/rzy/dpu-flow-ai/dronet-v3-13348430/Dataset_PULP_Dronet_v3.zip', str(dest)],
        check=True,
    )
    require(dest.is_file() and sha(dest) == DRONET_ZIP_SHA256, 'MinIO DroNet ZIP SHA mismatch')
    try:
        tmp_part = Path(f'/tmp/.Dataset_PULP_Dronet_v3.zip.{os.getpid()}.tmp')
        shutil.copy2(dest, tmp_part)
        os.replace(tmp_part, tmp_cache)
        if tmp_cache.is_file() and sha(tmp_cache) == DRONET_ZIP_SHA256:
            return tmp_cache
    except Exception:
        pass
    return dest


def diag_and_recover_dpus(pw: str, collect_journal: bool = True):
    import base64
    remote_code = r"""import glob, json, os, shutil, subprocess, sys, time
from pathlib import Path
node = int(sys.argv[1])
PCI = Path('/sys/bus/pci/devices')
NIC = '0002:02:00.0'
SSO = '0002:04:00.0'
HP2M = Path('/sys/kernel/mm/hugepages/hugepages-2048kB')
exp_mac = '02:dc:00:00:52:00' if node == 52 else '02:dc:00:00:53:00'
actions = []

def cmd(*a):
    return subprocess.check_output(a, text=True, stderr=subprocess.STDOUT, timeout=40).strip()

def driver(n):
    return (PCI / n / 'driver').resolve().name if (PCI / n / 'driver').exists() else None

def bind(n, d):
    p = PCI / n
    if driver(n):
        (p / 'driver/unbind').write_text(n)
    (p / 'driver_override').write_text(d or '\n')
    if d:
        Path('/sys/bus/pci/drivers/' + d + '/bind').write_text(n)

def cfg_fec(txt):
    for line in (txt or '').splitlines():
        if line.startswith('Configured FEC encodings:'):
            return line.split(':', 1)[1].strip().lower().split()
    return []

def snap():
    names = [NIC, SSO, '0002:0f:00.2', '0002:03:00.0']
    link = (lambda: [x for x in json.loads(cmd('ip', '-j', 'addr', 'show', 'eth0')) if x.get('ifname') == 'eth0']) if Path('/sys/class/net/eth0').exists() else (lambda: [])
    return dict(
        drivers={n: driver(n) for n in names},
        overrides={n: (PCI / n / 'driver_override').read_text().strip() for n in names},
        eth0=link(),
        fec=cmd('ethtool', '--show-fec', 'eth0') if Path('/sys/class/net/eth0').exists() else '',
        huge={p.name: {k: int((p / k).read_text()) for k in ['nr_hugepages', 'free_hugepages', 'resv_hugepages']} for p in HP2M.parent.iterdir()},
        vfs={p.name: (p / 'sriov_numvfs').read_text().strip() for p in PCI.iterdir() if (p / 'sriov_numvfs').exists()},
        sso_quota={n: (PCI / n / 'limits/ssow').read_text().strip() for n in [SSO, '0002:05:00.0', '0002:06:00.0']},
        echo=cmd('systemctl', 'show', 'compin-sdp-echo.service', '-p', 'ActiveState', '-p', 'SubState'),
    )

# 1. Stop/reset any transient tn2p3-* or tn2b2-* systemd units (never touch compin-sdp-echo.service)
uout = cmd('systemctl', 'list-units', 'tn2*', '--all', '--no-legend', '--plain')
for line in uout.splitlines():
    toks = line.split()
    if toks and (toks[0].startswith('tn2p3-') or toks[0].startswith('tn2b2-')):
        u = toks[0]
        subprocess.run(['systemctl', 'stop', u], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(['systemctl', 'reset-failed', u], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        actions.append(f'stopped_unit:{u}')

# 2. Terminate any stray tilenic_stage2_dpu / tilenic_stage2_relay processes
for p in Path('/proc').iterdir():
    if not p.name.isdigit():
        continue
    try:
        comm = (p / 'comm').read_text().strip()
        if comm in ('tilenic_stage2_d', 'tilenic_stage2_r', 'tilenic_stage2_dpu', 'tilenic_stage2_relay'):
            os.kill(int(p.name), 15)
            time.sleep(0.5)
            if p.exists():
                os.kill(int(p.name), 9)
                time.sleep(0.2)
            actions.append(f'killed_proc:{comm}:{p.name}')
    except Exception:
        pass

# 3. Clean leftover /run/compin-b2-* hugetlbfs mounts & release 2M hugepages ONLY (leave 512M untouched)
for mdir in sorted(Path('/run').glob('compin-b2-*')):
    if mdir.is_dir():
        if subprocess.run(['mountpoint', '-q', str(mdir)]).returncode == 0:
            for item in mdir.iterdir():
                item.unlink()
            cmd('umount', str(mdir))
            actions.append(f'unmounted:{mdir}')
        mdir.rmdir()
        actions.append(f'rmdir:{mdir}')

hp_dead = time.monotonic() + 5.0
if int((HP2M / 'nr_hugepages').read_text()) != 0:
    actions.append(f"reset_hp2m:{int((HP2M / 'nr_hugepages').read_text())}->0")
    while True:
        (HP2M / 'nr_hugepages').write_text('0')
        if int((HP2M / 'nr_hugepages').read_text()) == 0 or time.monotonic() >= hp_dead:
            break
        time.sleep(0.1)

# 4. Restore SSO (None) and NIC (octeontx2-nicpf)
sso_ovr = (PCI / SSO / 'driver_override').read_text().strip()
if driver(SSO) is not None or sso_ovr not in ('', '(null)'):
    if driver(SSO) is not None:
        bind(SSO, None)
    (PCI / SSO / 'driver_override').write_text('\n')
    actions.append('restored_sso_driver')

nic_ovr = (PCI / NIC / 'driver_override').read_text().strip()
if driver(NIC) != 'octeontx2-nicpf' or nic_ovr not in ('', '(null)'):
    if driver(NIC) != 'octeontx2-nicpf':
        bind(NIC, 'octeontx2-nicpf')
    (PCI / NIC / 'driver_override').write_text('\n')
    actions.append('restored_nic_driver')

for _ in range(100):
    if Path('/sys/class/net/eth0').exists():
        break
    time.sleep(0.1)
assert Path('/sys/class/net/eth0').exists(), 'eth0 missing'

# 5. Repair eth0 MAC/MTU/FEC/UP/LOWER_UP if needed
cur_eth = [x for x in json.loads(cmd('ip', '-j', 'addr', 'show', 'eth0')) if x.get('ifname') == 'eth0'][0]
cur_fec = cfg_fec(cmd('ethtool', '--show-fec', 'eth0'))
need_net = (
    cur_eth.get('address') != exp_mac
    or cur_eth.get('mtu') != 1500
    or 'UP' not in cur_eth.get('flags', [])
    or 'LOWER_UP' not in cur_eth.get('flags', [])
    or cur_fec != ['rs']
)
if need_net:
    cmd('ip', 'link', 'set', 'eth0', 'down')
    if cur_eth.get('address') != exp_mac:
        cmd('ip', 'link', 'set', 'eth0', 'address', exp_mac)
    if cur_eth.get('mtu') != 1500:
        cmd('ip', 'link', 'set', 'eth0', 'mtu', '1500')
    if cur_fec != ['rs']:
        cmd('ethtool', '--set-fec', 'eth0', 'encoding', 'rs')
    cmd('ip', 'link', 'set', 'eth0', 'up')
    actions.append(f'repaired_eth0:was_mac={cur_eth.get("address")},mtu={cur_eth.get("mtu")},flags={cur_eth.get("flags")},fec={cur_fec}')
    ldead = time.monotonic() + 30.0
    while time.monotonic() < ldead:
        chk = [x for x in json.loads(cmd('ip', '-j', 'addr', 'show', 'eth0')) if x.get('ifname') == 'eth0']
        if chk and 'LOWER_UP' in chk[0].get('flags', []):
            break
        time.sleep(0.25)

for pat in ('/tmp/tn2-b2-*', '/tmp/tn2-p3-*'):
    for p in glob.glob(pat):
        shutil.rmtree(p, ignore_errors=True)

time.sleep(0.5)
final = snap()
assert final['drivers'][NIC] == 'octeontx2-nicpf', final['drivers']
assert final['drivers'][SSO] is None, final['drivers']
assert final['huge']['hugepages-2048kB'] == {'nr_hugepages': 0, 'free_hugepages': 0, 'resv_hugepages': 0}, final['huge']
if node == 53:
    assert final['drivers']['0002:0f:00.2'] == 'vfio-pci', final['drivers']
    assert 'ActiveState=active' in final['echo'], final['echo']
    assert final['huge']['hugepages-524288kB']['nr_hugepages'] == 2, final['huge']
e0 = final['eth0'][0]
assert e0['address'] == exp_mac and e0['mtu'] == 1500 and 'UP' in e0['flags'] and 'LOWER_UP' in e0['flags'], e0
assert cfg_fec(final['fec']) == ['rs'], final['fec']
print(json.dumps(dict(node=node, actions=actions, snap=final), indent=2))
"""
    b64 = base64.b64encode(remote_code.encode()).decode()
    out = {}
    for n in (52, 53):
        cli = ssh_connect(n, pw)
        try:
            jlog = ''
            if collect_journal:
                jlog, _ = ssh_run(
                    cli,
                    'journalctl -u tn2p3-24e98b5498a8 -n 120 --no-pager || true; '
                    'echo "===UNITS==="; systemctl list-units "tn2*" --all --no-pager || true',
                    pw, sudo=True, timeout_s=30,
                )
            rout, _ = ssh_run(
                cli,
                f'python3 -c \'import base64,sys;exec(base64.b64decode("{b64}").decode())\' {n}',
                pw, sudo=True, timeout_s=90,
            )
            item = json.loads(rout)
            if collect_journal:
                item['journal_and_units'] = jlog
            out[str(n)] = item
        finally:
            cli.close()
    return out


def wilcoxon_two_sided(diffs):
    nz = [d for d in diffs if d != 0.0]
    n = len(nz)
    if n == 0:
        return dict(n_nonzero=0, w_stat=0.0, z=0.0, p_two_sided=1.0)
    indexed = sorted((abs(d), i, 1 if d > 0 else -1) for i, d in enumerate(nz))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][0] == indexed[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    w_plus = sum(r for (_, _, s), r in zip(indexed, ranks) if s > 0)
    w_minus = sum(r for (_, _, s), r in zip(indexed, ranks) if s < 0)
    w_stat = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_stat - mean_w) / math.sqrt(var_w) if var_w > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return dict(n_nonzero=n, w_stat=float(w_stat), z=float(z), p_two_sided=float(p))


def mcnemar_exact(a, b):
    n01 = sum((not x) and bool(y) for x, y in zip(a, b))
    n10 = sum(bool(x) and (not y) for x, y in zip(a, b))
    n = n01 + n10
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / (1 << n)) if n else 1.0
    return dict(n01=n01, n10=n10, p_two_sided=float(p))


def paired_bootstrap(diffs, seed: int = 20261114, draws: int = 10000):
    d = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    means, meds = [], []
    for _ in range(0, draws, 500):
        idx = rng.integers(0, len(d), (500, len(d)))
        s = d[idx]
        means.extend(s.mean(1))
        meds.extend(np.median(s, axis=1))
    return dict(
        mean=float(d.mean()),
        median=float(np.median(d)),
        mean_ci95=[float(x) for x in np.percentile(means, [2.5, 97.5])],
        median_ci95=[float(x) for x in np.percentile(meds, [2.5, 97.5])],
    )


def summarize_rows(rows, horizon_ms=20000.0):
    pos = [r for r in rows if r['label'] == 1]
    neg = [r for r in rows if r['label'] == 0]
    tp = [r['warning_ms'] for r in pos if r['alarm'] and r['warning_ms'] is not None and r['warning_ms'] <= horizon_ms]
    fp_list = [r for r in neg if r['alarm'] and r['warning_ms'] is not None and r['warning_ms'] <= horizon_ms]
    late_pos = sum(1 for r in pos if r['alarm'] and (r['warning_ms'] is None or r['warning_ms'] > horizon_ms))
    late_neg = sum(1 for r in neg if r['alarm'] and (r['warning_ms'] is None or r['warning_ms'] > horizon_ms))
    j = [min(r['warning_ms'], horizon_ms) if (r['alarm'] and r['warning_ms'] is not None) else horizon_ms for r in pos]
    excess = [
        r['transmitted_ranks'] - r['tiles_at_alarm']
        for r in pos
        if r['alarm'] and r['warning_ms'] is not None and r['warning_ms'] <= horizon_ms and r['tiles_at_alarm'] is not None
    ]
    return dict(
        frames=len(rows),
        positive=len(pos),
        negative=len(neg),
        tp=len(tp),
        fn=len(pos) - len(tp),
        fp=len(fp_list),
        tn=len(neg) - len(fp_list),
        late_pos_after_horizon=late_pos,
        late_neg_after_horizon=late_neg,
        tpr=float(len(tp) / len(pos)) if pos else None,
        fpr=float(len(fp_list) / len(neg)) if neg else None,
        tp_mean_ms=float(np.mean(tp)) if tp else None,
        tp_median_ms=float(np.median(tp)) if tp else None,
        tp_p90_ms=float(np.percentile(tp, 90)) if tp else None,
        j20_mean_ms=float(np.mean(j)) if j else None,
        j20_median_ms=float(np.median(j)) if j else None,
        pos_tiles_mean=float(np.mean([r['transmitted_ranks'] for r in pos])) if pos else None,
        tp_tiles_mean=float(np.mean([r['transmitted_ranks'] for r in pos if r['alarm'] and r['warning_ms'] <= horizon_ms])) if tp else None,
        all_tiles_mean=float(np.mean([r['transmitted_ranks'] for r in rows])),
        bytes_tx_mean=float(np.mean([r['transmitted_ranks'] * DATA_WIRE_BYTES for r in rows])),
        bytes_saved_vs_full_pct=float(100.0 * (1.0 - np.mean([r['transmitted_ranks'] for r in rows]) / 256.0)),
        excess_tiles_after_alarm_mean=float(np.mean(excess)) if excess else None,
        completion_ms_mean=float(np.mean([r['completion_ms'] for r in rows])),
        completion_ms_p90=float(np.percentile([r['completion_ms'] for r in rows], 90)),
        window0_ready_ms_median=float(np.median([r['window0_ready_ns'] / 1e6 for r in rows])),
        worker_score_cpu_ms_median=float(np.median([r['worker_score_cpu_ns'] / 1e6 for r in rows])),
    )


class IndependentStreamQueue:
    """Exact replica of C tn_queue for validating S3-HW logs."""
    def __init__(self, qpolicy: int, capacity: int, ttl_ns: int, horizon_ns: int, interval_ns: int):
        self.qpolicy = qpolicy
        self.capacity = capacity
        self.ttl_ns = ttl_ns
        self.horizon_ns = horizon_ns
        self.interval_ns = interval_ns
        self.entries = {}  # id -> (score_f32, serial, ready_ns)
        self.seen = set()
        self.offered = 0
        self.admitted = 0
        self.tail = 0
        self.push = 0
        self.committed = 0
        self.cancelled = 0
        self.expired_ttl = 0
        self.stopped_or_expired_frames = set()

    def admit(self, qid: int, score_val: float, now_ns: int):
        require(0 <= qid < 16384 and qid not in self.seen, f'dup queue id {qid}')
        self.seen.add(qid)
        sc = f32(score_val)
        ent = (sc, self.offered, now_ns)
        self.offered += 1
        if len(self.entries) < self.capacity:
            self.entries[qid] = ent
            self.admitted += 1
            return 1, (1 << 32) - 1
        victim = min(self.entries, key=lambda i: (self.entries[i][0], -self.entries[i][1]))
        if self.qpolicy == 2 and sc > self.entries[victim][0]:
            del self.entries[victim]
            self.entries[qid] = ent
            self.admitted += 1
            self.push += 1
            return 1, victim
        self.tail += 1
        return 0, (1 << 32) - 1

    def cancel(self, f: int, t: int, qnow: int, origin: int):
        qid = f * 256 + t
        require(qid in self.entries, f'cancel missing qid {qid}')
        rel = f * self.interval_ns
        # Must either have STOP feedback before qnow or per-frame horizon elapsed
        if f not in self.stopped_or_expired_frames:
            require(qnow - origin >= rel + self.horizon_ns, f'premature cancel f={f}')
            self.stopped_or_expired_frames.add(f)
        del self.entries[qid]
        self.cancelled += 1

    def expire_ttl(self, f: int, t: int, qnow: int):
        qid = f * 256 + t
        require(qid in self.entries, f'ttl missing qid {qid}')
        require(self.ttl_ns > 0 and qnow - self.entries[qid][2] > self.ttl_ns, f'premature ttl f={f} t={t}')
        del self.entries[qid]
        self.expired_ttl += 1

    def peek(self):
        if not self.entries:
            return -1
        if self.qpolicy == 0:
            return min(self.entries, key=lambda i: (self.entries[i][1],))
        return min(self.entries, key=lambda i: (-self.entries[i][0], self.entries[i][1]))

    def commit(self, qid: int):
        require(qid == self.peek() and qid >= 0, f'queue commit mismatch got={qid} expected={self.peek()}')
        del self.entries[qid]
        self.committed += 1


def audit_phase3_batch(sender_lines, relay_lines, receivers, cases, images, model_path,
                       fam_lib, coord_lib, rates, bin_ns, predictor, host_submissions,
                       stream_group=0, stream_interval_ms=0, ttl_ms=0, horizon_ms=60000):
    sender = [json.loads(ln) for ln in sender_lines if ln.startswith('{')]
    relay = [json.loads(ln) for ln in relay_lines if ln.startswith('{')]
    require(sender and sender[-1].get('complete') is True, 'sender incomplete')
    require(relay and relay[-1].get('complete') is True, 'relay incomplete')
    ready_ev = next((e for e in sender if e.get('ready') is True), None)
    require(ready_ev and 'switch_warm_median_rtt_ns' in ready_ev, 'sender switch handshake missing')

    submissions = {h['frame']: h for h in host_submissions}
    require(len(submissions) == len(cases), 'host submission count mismatch')

    specs = {c['frame']: c for c in cases}
    ref_bits = {}
    ref_vals = {}
    contig_orders = {}
    score_cache = {}
    for f, c in specs.items():
        if c['policy'] in (1, 2, 6, 9, 10):
            a = np.zeros(256, np.float32)
        else:
            skey = (c['image'], str(model_path))
            if skey not in score_cache:
                score_cache[skey] = score_frame_x86(fam_lib, model_path, images[c['image']])
            a = score_cache[skey]
        ref_vals[f] = a
        ref_bits[f] = a.view(np.uint32)
        if c['policy'] == 11:
            contig_orders[f] = contig_order_x86(coord_lib, a, 0.0, 0.5)

    is_stream = (stream_group > 1)
    qmod = IndependentStreamQueue(
        qpolicy=cases[0]['queue_policy'],
        capacity=cases[0]['capacity'],
        ttl_ns=ttl_ms * 1_000_000,
        horizon_ns=horizon_ms * 1_000_000,
        interval_ns=stream_interval_ms * 1_000_000,
    ) if is_stream else None

    scores = {f: {} for f in specs}
    committed = {f: set() for f in specs}
    rank_tiles = {f: {} for f in specs}
    attempts = {f: {} for f in specs}
    pending = None
    origin = None
    previous_emit = 0
    tx = []
    ref_frames = set()
    queue_summary = None
    stop_rx_times = {}

    for e in sender:
        kind = e.get('type')
        if kind == 'episode_start':
            require(pending is None, 'episode reset with pending pkt')
            origin = e['ns']
            previous_emit = origin
        elif kind == 'feedback':
            if is_stream and e['extra'] == STOP:
                qmod.stopped_or_expired_frames.add(e['frame'])
                stop_rx_times.setdefault(e['frame'], e['ns'])
        elif kind == 'score':
            f, t = e['frame'], e['tile']
            require(t not in scores[f] and e['bits'] == int(ref_bits[f][t]), f'score bit mismatch f={f} t={t}')
            scores[f][t] = (struct.unpack('<f', struct.pack('<I', e['bits']))[0], e['ns'])
        elif kind in ('queue_admit', 'queue_tail'):
            require(is_stream, 'unexpected queue event in group=1')
            f, t = e['frame'], e['tile']
            exp_admit, exp_evict = qmod.admit(f * 256 + t, float(ref_vals[f][t]), e['ns'])
            require(exp_admit == (1 if kind == 'queue_admit' else 0), f'queue admit mismatch f={f} t={t}')
            got_evict = e['extra'] if e['extra'] < (1 << 32) else (1 << 32) - 1
            require(got_evict == exp_evict, f'queue pushout victim mismatch got={got_evict} exp={exp_evict}')
        elif kind == 'queue_cancel':
            require(is_stream, 'unexpected queue_cancel in group=1')
            qmod.cancel(e['frame'], e['tile'], e['ns'], origin)
        elif kind == 'queue_ttl':
            require(is_stream, 'unexpected queue_ttl in group=1')
            qmod.expire_ttl(e['frame'], e['tile'], e['ns'])
        elif kind == 'commit':
            require(pending is None and origin is not None and e['ns'] >= previous_emit, 'invalid wire commit')
            f, t = e['frame'], e['tile']
            c = specs[f]
            expected_dl = origin + trace_deadline(rates, bin_ns, e['ns'] - origin, e['wire_bytes'] * 8, c['phase_ns'])
            require(e['deadline_ns'] == expected_dl, 'trace deadline mismatch')
            if e['extra'] == DATA:
                require(e['wire_bytes'] == 866, 'DATA wire charge')
                r, a = e['rank'], e['attempt']
                eligible = {tile: v for tile, (v, ns) in scores[f].items() if ns <= e['ns']}
                require(e['known'] == int(t in eligible), 'future score used')
                require(e['bits'] == (int(ref_bits[f][t]) if t in eligible else 0), 'commit score bits mismatch')
                require(a == attempts[f].get(r, 0) + 1, 'attempt seq')
                if a == 1:
                    require(r == len(rank_tiles[f]) and t not in committed[f], 'rank/tile dup')
                    if is_stream:
                        qmod.commit(f * 256 + t)
                    elif c['policy'] == 11:
                        require(len(eligible) == 256 and contig_orders[f][r] == t, 'contig schedule mismatch')
                    else:
                        order = permutation(c['policy'], c['seed'] & 0xffffffff or 1)
                        require(select(c['policy'], order, eligible, committed[f]) == t, 'causal schedule mismatch')
                    rank_tiles[f][r] = t
                    committed[f].add(t)
                attempts[f][r] = a
            else:
                require(e['extra'] in (END, EXPIRED) and e['wire_bytes'] == 138, 'END wire charge')
            pending = e
        elif kind == 'emit':
            require(pending is not None and e['ns'] >= pending['deadline_ns'], 'early emit')
            for k in ('frame', 'tile', 'rank', 'attempt', 'bits', 'known', 'wire_bytes', 'deadline_ns', 'extra'):
                require(e[k] == pending[k], f'emit changed {k}')
            if e['extra'] == DATA:
                tx.append(e)
            previous_emit = e['ns']
            pending = None
        elif kind == 'reference':
            f = e['frame']
            require(len(scores[f]) == 256 and f not in ref_frames, 'reference check')
            ref_frames.add(f)
        elif kind == 'queue_summary':
            queue_summary = e

    require(pending is None and ref_frames == set(specs), 'incomplete sender frames')
    if is_stream:
        require(queue_summary is not None, 'missing queue_summary')
        require(len(qmod.entries) == 0, 'queue not drained at episode end')
        require(
            queue_summary['offered'] == qmod.offered
            and queue_summary['admitted'] == qmod.admitted
            and queue_summary['tail'] == qmod.tail
            and queue_summary['pushout'] == qmod.push
            and queue_summary['committed'] == qmod.committed
            and queue_summary['cancelled'] == qmod.cancelled
            and queue_summary['expired_ttl'] == qmod.expired_ttl,
            f'queue_summary count mismatch log={queue_summary} audit={vars(qmod)}',
        )

    ge = [r for r in relay if r.get('type') == 'ge_receive']
    require(len(ge) == len(tx), f'switch conservation mismatch tx={len(tx)} rx={len(ge)}')
    for emitted, recvd in zip(tx, ge):
        require(all(recvd[k] == emitted[k] for k in ('frame', 'tile', 'rank', 'attempt', 'wire_bytes')), 'switch tuple mismatch')
        require(recvd['extra'] == 0, 'unexpected GE loss in switch forward audit')

    require(len(receivers) == len(specs), 'receiver frame count')
    replay_cache = {}
    snapshots = 0
    max_replay_err = 0.0
    rows = []
    if is_stream:
        stream_origin = next(e['ns'] for e in sender if e.get('type') == 'episode_start')

    for s in receivers:
        c = s['case']
        f = c['frame']
        require(c == specs[f] and s['closed'], f'receiver unclosed frame {f}')
        require(s['transmitted_ranks'] == len(rank_tiles[f]), 'receiver rank balance')
        arrivals = [(a['rank'], a['tile']) for a in s['arrivals']]
        deliveries = [(d['rank'], d['tile']) for d in s['deliveries']]
        require(arrivals == deliveries, 'arrivals/deliveries mismatch in UDP mode')
        order = [d['tile'] for d in s['deliveries']]
        alarm_snap = None
        for h in s['history']:
            ids = h['tile_ids']
            require(ids == order[:len(ids)], 'snapshot order mismatch')
            canvas = np.zeros((256, 256, 3), np.uint8)
            mask = np.zeros((256, 256), np.float32)
            for t in ids:
                y, x = divmod(t, 16)
                canvas[y * 16:y * 16 + 16, x * 16:x * 16 + 16] = images[c['image']][y * 16:y * 16 + 16, x * 16:x * 16 + 16]
                mask[y * 16:y * 16 + 16, x * 16:x * 16 + 16] = 1.0
            require(hashlib.sha256(canvas.tobytes()).hexdigest() == h['canvas_sha256'], 'snapshot canvas sha mismatch')
            require(hashlib.sha256(mask.tobytes()).hexdigest() == h['mask_sha256'], 'snapshot mask sha mismatch')
            require(all(d['ns'] <= h['snapshot_ns'] for d in s['deliveries'][:len(ids)]), 'snapshot causality violated')
            ckey = (c['task'], c['image'], sum(1 << t for t in ids))
            if ckey not in replay_cache:
                ch_in = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
                if c['task'] == 2:
                    ch_in = np.concatenate((ch_in, mask[None]), axis=0)
                replay_cache[ckey] = float(predictor(ch_in, c))
            err = abs(replay_cache[ckey] - h['probability'])
            max_replay_err = max(max_replay_err, err)
            require(err < 1e-6, f'prediction replay error {err}')
            snapshots += 1
            if alarm_snap is None and h['probability'] > ALARM_THRESHOLD:
                alarm_snap = h
        first = next((h for h in s['history'] if h['probability'] > ALARM_THRESHOLD), None)
        require(s['alarm'] == bool(first), 'alarm mismatch')
        sub = submissions[f]
        if is_stream:
            start = stream_origin + f * (stream_interval_ms * 1_000_000)
        else:
            start = next(e['ns'] for e in sender if e.get('type') == 'episode_start' and e['frame'] == f)
        w0_tiles = permutation(c['policy'], c['seed'] & 0xffffffff or 1)[:16] if c['policy'] == 5 else range(256)
        w0_ready_ns = max(scores[f][t][1] for t in w0_tiles) - start
        rows.append(dict(
            frame=f,
            cluster=c['cluster'],
            label=c['label'],
            alarm=s['alarm'],
            warning_ms=(first['finished_ns'] - sub['submitted_ns']) / 1e6 if first else None,
            completion_ms=(s['end_ack_ns'] - sub['submitted_ns']) / 1e6,
            transmitted_ranks=s['transmitted_ranks'],
            tiles_at_alarm=len(alarm_snap['tile_ids']) if alarm_snap else None,
            full256_probability=float(s['history'][-1]['probability']) if s['history'] and len(s['history'][-1]['tile_ids']) == 256 else None,
            window0_ready_ns=int(w0_ready_ns),
            worker_score_cpu_ns=sum(e['extra'] for e in sender if e.get('type') == 'score' and e['frame'] == f),
            submit_retries=sub.get('submit_retries', 0),
        ))

    cpu = [e for e in sender if e.get('type') == 'cpu_summary']
    require(len(cpu) == 1, 'missing cpu_summary')
    out = dict(
        passed=True,
        frames=len(cases),
        wire_data_packets=len(tx),
        snapshots=snapshots,
        max_replay_error=float(max_replay_err),
        switch_first_rtt_ns=ready_ev['switch_first_rtt_ns'],
        switch_warm_median_rtt_ns=ready_ev['switch_warm_median_rtt_ns'],
        cpu_summary=cpu[0],
        summary=summarize_rows(rows),
        rows=rows,
    )
    if is_stream:
        out['queue_summary'] = queue_summary
    return out


# ---------------------------------------------------------------------------
# S4c: Unclamped Matched-FPR Full calibration on RTX 4090 D (Fire & Obstacle)
# ---------------------------------------------------------------------------

def eval_full_canvas_probs(predictor, imgs):
    probs = []
    for im in imgs:
        ch = im.transpose(2, 0, 1).astype(np.float32) / 255.0
        if getattr(predictor, '_task', 1) == 2:
            mask = np.ones((1, 256, 256), np.float32)
            ch = np.concatenate((ch, mask), axis=0)
        p = float(predictor(ch, {}))
        probs.append(p)
    return probs


def above_thr(x: float) -> float:
    return min(0.999999, float(x) + 1e-6)


def rethreshold_full_rows(full_batch_rows, full_probs, tau: float):
    """Uses exact measured Full hardware completion_ms for every frame when re-thresholding tau."""
    rows = []
    for r in full_batch_rows:
        f = r['frame']
        p = r['full256_probability'] if r.get('full256_probability') is not None else full_probs[f]
        alarm = bool(p > tau)
        rows.append(dict(
            frame=f,
            cluster=r['cluster'],
            label=r['label'],
            alarm=alarm,
            warning_ms=r['completion_ms'] if alarm else None,
            completion_ms=r['completion_ms'],
            transmitted_ranks=r['transmitted_ranks'],
            tiles_at_alarm=256 if alarm else None,
            window0_ready_ns=r['window0_ready_ns'],
            worker_score_cpu_ns=r['worker_score_cpu_ns'],
        ))
    return rows


def paired_compare_rows(rows_a, rows_b):
    ra = {r['frame']: r for r in rows_a}
    rb = {r['frame']: r for r in rows_b}
    require(set(ra) == set(rb), 'paired compare frame mismatch')
    j20 = lambda r: min(r['warning_ms'], 20000.0) if (r['alarm'] and r['warning_ms'] is not None and r['warning_ms'] <= 20000.0) else 20000.0
    pos_diffs = [j20(ra[f]) - j20(rb[f]) for f in sorted(ra) if ra[f]['label'] == 1]
    pos_tiles = [ra[f]['transmitted_ranks'] - rb[f]['transmitted_ranks'] for f in sorted(ra) if ra[f]['label'] == 1]
    tp_a = [ra[f]['alarm'] and ra[f]['warning_ms'] <= 20000.0 for f in sorted(ra) if ra[f]['label'] == 1]
    tp_b = [rb[f]['alarm'] and rb[f]['warning_ms'] <= 20000.0 for f in sorted(ra) if ra[f]['label'] == 1]
    fp_a = [ra[f]['alarm'] and ra[f]['warning_ms'] <= 20000.0 for f in sorted(ra) if ra[f]['label'] == 0]
    fp_b = [rb[f]['alarm'] and rb[f]['warning_ms'] <= 20000.0 for f in sorted(ra) if ra[f]['label'] == 0]
    return dict(
        j20_diff=paired_bootstrap(pos_diffs),
        j20_wilcoxon=wilcoxon_two_sided(pos_diffs),
        pos_tiles_diff=paired_bootstrap(pos_tiles),
        mcnemar_tp=mcnemar_exact(tp_a, tp_b),
        mcnemar_fp=mcnemar_exact(fp_a, fp_b),
    )


def run_s4c_calibration(fire_pred, obs_pred, fire_val_meta, fire_val_imgs, fire_meta, fire_test_imgs,
                        obs_val_meta, obs_val_imgs, obs_meta, obs_test_imgs,
                        phys_fire_batches, phys_obs_batches):
    # Mark task attr so eval_full_canvas_probs knows 3ch vs 4ch
    fire_pred._task = 1
    obs_pred._task = 2

    fire_val_probs = eval_full_canvas_probs(fire_pred, fire_val_imgs)
    fire_test_probs = eval_full_canvas_probs(fire_pred, fire_test_imgs)
    obs_val_probs = eval_full_canvas_probs(obs_pred, obs_val_imgs)
    obs_test_probs = eval_full_canvas_probs(obs_pred, obs_test_imgs)

    # Verify Full physical hardware history[-1]['probability'] matches GPU eval_full_canvas_probs identically
    for bid, b in phys_fire_batches.items():
        if 'Full' in bid and b['rows']:
            for r in b['rows']:
                if r.get('full256_probability') is not None:
                    require(abs(r['full256_probability'] - fire_test_probs[r['frame']]) < 1e-6, f'{bid} full prob mismatch')
    for bid, b in phys_obs_batches.items():
        if 'Full' in bid and b['rows']:
            for r in b['rows']:
                if r.get('full256_probability') is not None:
                    require(abs(r['full256_probability'] - obs_test_probs[r['frame']]) < 1e-6, f'{bid} obs full prob mismatch')

    # Compute Fire thresholds (NO 0.80 clamp!)
    fv_neg = sorted((p for p, m in zip(fire_val_probs, fire_val_meta) if m['label'] == 0), reverse=True)
    ft_neg = sorted((p for p, m in zip(fire_test_probs, fire_meta) if m['label'] == 0), reverse=True)
    fire_thrs = collections.OrderedDict([
        ('default_0.80', 0.80),
        ('val_fp0', above_thr(fv_neg[0])),
        ('val_fp1', above_thr(fv_neg[1])),
        ('test_oracle_fp0', above_thr(ft_neg[0])),
        ('test_oracle_fp1_matched_fpr', above_thr(ft_neg[1])),
    ])
    for t in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99]:
        fire_thrs[f'grid_{t:.2f}'] = t

    fire_results = {}
    for rate_label, full_b, comp_batches in phys_fire_batches_grouped(phys_fire_batches):
        if full_b is None:
            continue
        per_thr = {}
        for tname, tau in fire_thrs.items():
            f_rows = rethreshold_full_rows(full_b['rows'], fire_test_probs, tau)
            comps = {cname: paired_compare_rows(cb['rows'], f_rows) for cname, cb in comp_batches.items() if cb is not None}
            per_thr[tname] = dict(tau=float(tau), summary=summarize_rows(f_rows), comparisons_method_minus_full=comps)
        fire_results[rate_label] = per_thr

    # Compute Obstacle thresholds (NO 0.80 clamp!)
    ov_neg = sorted((p for p, m in zip(obs_val_probs, obs_val_meta) if m['label'] == 0), reverse=True)
    ot_neg = sorted((p for p, m in zip(obs_test_probs, obs_meta) if m['label'] == 0), reverse=True)
    obs_thrs = collections.OrderedDict([
        ('default_0.80', 0.80),
        ('val_alpha_3_31', above_thr(ov_neg[int(math.floor(len(ov_neg) * 3.0 / 31.0))])),
        ('test_oracle_fp0', above_thr(ot_neg[0])),
        ('test_oracle_fp1', above_thr(ot_neg[1])),
        ('test_oracle_fp2', above_thr(ot_neg[2])),
        ('test_oracle_fp3', above_thr(ot_neg[3])),
    ])
    for t in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.99]:
        obs_thrs[f'grid_{t:.2f}'] = t

    obs_full_b = phys_obs_batches.get('M4-500k-Full')
    obs_results = {}
    if obs_full_b is not None:
        obs_comps_src = {
            k: phys_obs_batches[k]
            for k in ('M4-500k-DW-INT8-Contig', 'M4-500k-DW-INT8-Preemptive', 'M4-500k-DW-INT8-w256', 'M4-500k-Raster')
            if k in phys_obs_batches
        }
        contig_b = phys_obs_batches.get('M4-500k-DW-INT8-Contig')
        if contig_b is not None:
            cfp = contig_b['summary']['fp']
            if 0 <= cfp < len(ot_neg):
                obs_thrs['test_oracle_matched_contig_fp'] = above_thr(ot_neg[cfp])
        for tname, tau in obs_thrs.items():
            f_rows = rethreshold_full_rows(obs_full_b['rows'], obs_test_probs, tau)
            comps = {cname: paired_compare_rows(cb['rows'], f_rows) for cname, cb in obs_comps_src.items()}
            obs_results[tname] = dict(tau=float(tau), summary=summarize_rows(f_rows), comparisons_method_minus_full=comps)

    return dict(
        note='Unclamped Full threshold calibration (NO 0.80 floor); Full latencies use exact physical Full 256-tile completion_ms.',
        fire_thresholds={k: float(v) for k, v in fire_thrs.items()},
        fire_neg_sorted_top5=[float(x) for x in ft_neg[:5]],
        fire_val_neg_sorted_top5=[float(x) for x in fv_neg[:5]],
        fire_by_rate=fire_results,
        obstacle_thresholds={k: float(v) for k, v in obs_thrs.items()},
        obstacle_neg_sorted_top6=[float(x) for x in ot_neg[:6]],
        obstacle_val_neg_sorted_top6=[float(x) for x in ov_neg[:6]],
        obstacle_500k=obs_results,
    )


def phys_fire_batches_grouped(phys_fire_batches):
    groups = [
        ('500000', 'B2-1-M1-500k-Full', ['B2-4-M1-500k-DW-INT8-Preemptive', 'B2-5-M1-500k-DW-INT8-Contig']),
        ('1000000', 'S4a-1M-Full', ['S4a-1M-DW-INT8-Preemptive', 'S4a-1M-DW-INT8-Contig']),
        ('2000000', 'S4a-2M-Full', ['S4a-2M-DW-INT8-Preemptive', 'S4a-2M-DW-INT8-Contig']),
        ('10000000', 'S4a-10M-Full', ['S4a-10M-DW-INT8-Preemptive', 'S4a-10M-DW-INT8-Contig']),
    ]
    out = []
    for rlab, fid, cids in groups:
        fb = phys_fire_batches.get(fid)
        comps = {cid: phys_fire_batches.get(cid) for cid in cids if cid in phys_fire_batches}
        out.append((rlab, fb, comps))
    return out


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main():
    global np
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--only-fire-100k', action='store_true')
    parser.add_argument('--diag-and-recover', action='store_true')
    parser.add_argument('--checkpoint-dir', type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument('--no-resume', action='store_true')
    args = parser.parse_args()

    pw = os.environ.get('DPU_SSH_PASSWORD', '')
    if not pw:
        raise RuntimeError('DPU_SSH_PASSWORD required')

    if args.diag_and_recover:
        diag_res = diag_and_recover_dpus(pw, collect_journal=True)
        print('===TMC_PHASE3_DIAG_BEGIN===', flush=True)
        print(json.dumps(diag_res, indent=2), flush=True)
        print('===TMC_PHASE3_DIAG_END===', flush=True)
        return

    # 1. GPU 1 exclusivity + deterministic CUDA
    apps_gpu1 = subprocess.check_output(
        ['nvidia-smi', '--id=1', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if apps_gpu1:
        raise RuntimeError(f'GPU 1 busy: {apps_gpu1}')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'unexpected CUDA count')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)

    lab = json.loads(urllib.request.urlopen('http://192.168.0.2:8240/api/status', timeout=4).read().decode())
    require(lab.get('active') is None, f"Lab status active={lab.get('active')}")

    preflight_diag = diag_and_recover_dpus(pw, collect_journal=False)
    log_progress(
        stage='preflight_dpu_ok',
        actions={k: v['actions'] for k, v in preflight_diag.items()},
    )

    work = Path(tempfile.mkdtemp(prefix='tmc-p3-host-'))
    os.environ['YOLO_CONFIG_DIR'] = str(work / 'yolo-cfg')
    (work / 'yolo-cfg').mkdir(parents=True, exist_ok=True)

    try:
        # 2. Load Fire datasets + models + predictor
        fire_dir = DATA_ROOT / 'results/issue-24/artifacts/model-selection-20261021'
        fire_sel = json.loads((fire_dir / 'selection.json').read_text())
        fire_meta = [r for r in fire_sel if r['split'] == 'test']
        fire_val_meta = [r for r in fire_sel if r['split'] == 'val']
        require(len(fire_meta) == 64 and collections.Counter(r['label'] for r in fire_meta) == {0: 32, 1: 32}, 'fire test cohort')
        m1_images = np.load(DATA_ROOT / 'results/issue-24/artifacts/tilenic-redesign-20261106/stage1-attempt04/m1-images.npy')
        require(m1_images.shape == (64, 256, 256, 3), 'm1 shape')
        for i, r in enumerate(fire_meta):
            require(hashlib.sha256(m1_images[i].tobytes()).hexdigest() == r['canvas_sha256'], f'fire test sha {i}')
        m1_images.setflags(write=False)

        with np.load(DATA_ROOT / 'results/issue-24/artifacts/semantic-v1-dpu-20261017/reference/canvases.npz') as arch:
            src_imgs = arch['images']
            sha_to_img = {hashlib.sha256(im.tobytes()).hexdigest(): im for im in src_imgs}
        fire_val_imgs = np.stack([sha_to_img[r['canvas_sha256']] for r in fire_val_meta])
        fire_val_imgs.setflags(write=False)

        # 3. Load Obstacle (M4 collision62 + val) datasets + models + predictor
        prep_dir = DATA_ROOT / 'results/issue-24/artifacts/tilenic-redesign-20261106/stage2-cpu-20261106'
        obs_freeze = json.loads((prep_dir / 'collision62/freeze.json').read_text())
        obs_meta = obs_freeze['samples']
        require(len(obs_meta) == 62 and collections.Counter(r['label'] for r in obs_meta) == {0: 31, 1: 31}, 'obs cohort')

        obs_dir = DATA_ROOT / 'results/issue-24/artifacts/obstacle-model-selection-20261021'
        obs_val_meta = [r for r in json.loads((obs_dir / 'selection.json').read_text()) if r['split'] == 'val']
        require(not ({r['group'] for r in obs_val_meta} & {r['group'] for r in obs_meta}), 'obs val/test leakage')

        dronet_zip = find_or_fetch_dronet_zip(work)
        obs_test_list = []
        obs_val_list = []
        with zipfile.ZipFile(dronet_zip) as zf:
            for r in obs_meta:
                im = np.asarray(ImageOps.pad(
                    Image.open(io.BytesIO(zf.read(r['relative_path']))).convert('RGB'),
                    (256, 256), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))
                require(im.shape == (256, 256, 3) and hashlib.sha256(im.tobytes()).hexdigest() == r['canvas_sha256'], 'obs test sha')
                obs_test_list.append(im)
            for r in obs_val_meta:
                im = np.asarray(ImageOps.pad(
                    Image.open(io.BytesIO(zf.read(r['relative_path']))).convert('RGB'),
                    (256, 256), method=Image.Resampling.BILINEAR, color=(0, 0, 0)))
                require(im.shape == (256, 256, 3) and hashlib.sha256(im.tobytes()).hexdigest() == r['canvas_sha256'], 'obs val sha')
                obs_val_list.append(im)
        m4_images = np.stack(obs_test_list)
        m4_images.setflags(write=False)
        obs_val_imgs = np.stack(obs_val_list)
        obs_val_imgs.setflags(write=False)

        # Load models (both Fire and Obstacle)
        fire_w = json.loads((fire_dir / 'physical-freeze.json').read_text())['weights']
        obs_w = {m['model']: m['sha256'] for m in obs_freeze['models']}
        models = {}
        for arch, mdir, expected_sha in [
            ('bnn-s2419', fire_dir, fire_w['bnn-s2419']),
            ('depthwise_int8-s2419', fire_dir, fire_w['depthwise_int8-s2419']),
            ('bnn-s2420', obs_dir, obs_w['bnn-s2420']),
            ('depthwise_int8-s2421', obs_dir, obs_w['depthwise_int8-s2421']),
        ]:
            mp = mdir / f'{arch}.bin'
            raw = mp.read_bytes()
            h = hashlib.sha256(raw).hexdigest()
            require(h == expected_sha, f'model hash mismatch {arch}')
            models[arch] = dict(path=mp, sha256=h, crc32=f'{zlib.crc32(raw):08x}')

        u2_path = DATA_ROOT / 'results/issue-24/artifacts/tilenic-redesign-20261106/stage23-runtime-cpu-20261106/prepared/traces/U2-3GPP-Obstructed.txt'
        require(sha(u2_path) == '09ca6cf0072f893b2f11d707aa798d2960143570d669103b9c230415a43f8c78', 'U2 trace hash')
        u2_tokens = u2_path.read_text().split()
        u2_bin_ns = int(u2_tokens[2])
        u2_rates = [int(x) for x in u2_tokens[3:]]
        require(len(u2_rates) == int(u2_tokens[1]), 'U2 trace count')

        # 4. Warm both GPU predictors on RTX 4090 D (GPU 1)
        predictors = {
            1: checkpoint_predictor(1, fire_dir / 'teacher.pt', 'cuda:0'),
            2: checkpoint_predictor(2, DATA_ROOT / 'results/issue-24/artifacts/obstacle-receiver-repair-20261023/anytime-s2420.pt', 'cuda:0'),
        }
        warm_times = {}
        for t_id, ch_cnt in [(1, 3), (2, 4)]:
            wt = []
            dummy = np.zeros((ch_cnt, 256, 256), np.float32)
            for _ in range(10):
                t0 = time.monotonic_ns()
                predictors[t_id](dummy, {})
                wt.append((time.monotonic_ns() - t0) / 1e6)
            warm_times[str(t_id)] = float(statistics.median(wt[2:]))
        log_progress(stage='gpu_warmed', gpu=torch.cuda.get_device_name(0), warm_median_ms=warm_times)

        fam_lib, coord_lib = build_host_libs(work)

        # Stage isolated C source tree
        src_stage = work / 'staged-src'
        shutil.copytree(REPO_ROOT / 'src', src_stage / 'src')
        shutil.copytree(REPO_ROOT / 'scripts', src_stage / 'scripts')
        (src_stage / 'src/tilenic_queue_overflow.h').write_text(PATCHED_QUEUE_H)
        (src_stage / 'src/tilenic_schedule.h').write_text(PATCHED_SCHEDULE_H)
        (src_stage / 'src/tilenic_stage2_common.h').write_text(PATCHED_COMMON_H)
        (src_stage / 'src/tilenic_stage2_io.h').write_text(PATCHED_IO_H)
        (src_stage / 'src/tilenic_stage2_dpu.c').write_text(PATCHED_DPU_C)
        (src_stage / 'src/tilenic_stage2_relay.c').write_text(PATCHED_RELAY_C)

        # Build batch list
        run_id = 0x544D4333
        batches = []

        def add_batch(group_tag, bid, label, task, model_name, policy, service, indices,
                      qpolicy=-1, capacity=0, stream_group=0, stream_interval_ms=0, ttl_ms=0,
                      horizon_ms=60000, full_flag=False):
            meta_src = fire_meta if task == 1 else obs_meta
            cases = []
            sess = (int.from_bytes(hashlib.sha256(bid.encode()).digest()[:4], 'big') & 0x7FFFFFFF) or 1
            for f_idx, img_idx in enumerate(indices):
                sample = meta_src[img_idx]
                cl = sample['cluster']
                if stream_group > 1 or service.isdigit():
                    phase = 0
                else:
                    phase = (int.from_bytes(hashlib.sha256((service + '\0' + cl).encode()).digest()[:8], 'big') % 2901) * 20_000_000
                seed = int.from_bytes(hashlib.sha256(f'GE241106\0{cl}\0{0}'.encode()).digest()[:8], 'big')
                cases.append(dict(
                    frame=f_idx, image=img_idx, cluster=cl, label=sample['label'],
                    canvas_sha256=sample['canvas_sha256'], task=task, run=run_id, session=sess,
                    mode=0, policy=policy, percent=0, host=0,
                    episode=(0 if stream_group > 1 else f_idx),
                    queue_policy=qpolicy, capacity=capacity,
                    seed=seed, cluster_key=cluster_key(cl), phase_ns=phase, full=full_flag,
                ))
            batches.append(dict(
                group_tag=group_tag, batch_id=bid, label=label, task=task, model=model_name,
                policy=policy, service=service,
                rate_bps=int(service) if service.isdigit() else None,
                trace=str(u2_path) if service == 'U2-3GPP-Obstructed' else None,
                stream_group=stream_group, stream_interval_ms=stream_interval_ms,
                ttl_ms=ttl_ms, horizon_ms=horizon_ms, cases=cases,
            ))

        # S3 stream order: exact 4 x [12 neg + 4 pos] from Fire test split
        neg_pool = [i for i, r in enumerate(fire_meta) if r['label'] == 0]
        pos_pool = [i for i, r in enumerate(fire_meta) if r['label'] == 1]
        s3_stream_idx = []
        for c_i in range(4):
            for k in range(12):
                s3_stream_idx.append(neg_pool[(c_i * 12 + k) % len(neg_pool)])
            for k in range(4):
                s3_stream_idx.append(pos_pool[(c_i * 4 + k) % len(pos_pool)])

        if args.smoke_only:
            smoke_s3_idx = neg_pool[:6] + pos_pool[:2]
            add_batch('smoke', 'P3-smoke-S3-8f-TTL', 'Smoke-S3-8f-Pushout-TTL', 1, 'depthwise_int8-s2419',
                      5, '500000', smoke_s3_idx, qpolicy=2, capacity=64,
                      stream_group=8, stream_interval_ms=500, ttl_ms=1200, horizon_ms=30000)
            obs_neg = [i for i, r in enumerate(obs_meta) if r['label'] == 0]
            obs_pos = [i for i, r in enumerate(obs_meta) if r['label'] == 1]
            smoke_m4_idx = [obs_pos[0], obs_neg[0], obs_pos[1], obs_neg[1]]
            add_batch('smoke', 'P3-smoke-M4-4f-Contig', 'Smoke-M4-4f-DW-INT8-Contig', 2, 'depthwise_int8-s2421',
                      11, '2000000', smoke_m4_idx)
        elif args.only_fire_100k:
            fire_all = list(range(64))
            add_batch('S4a-HW', 'S4a-100k-DW-INT8-Preemptive', 'DW-INT8-Preemptive-w16-to-256',
                      1, 'depthwise_int8-s2419', 5, '100000', fire_all, horizon_ms=60000)
        else:
            # S3-HW: 12 continuous 64-frame hardware queue streams
            s3_qpols = [
                (0, 0, 'FIFO'),
                (1, 0, 'Priority-tail'),
                (2, 0, 'Priority-pushout'),
                (2, 3000, 'Priority-pushout-TTL'),
            ]
            for svc, h_ms in [('500000', 45000), ('U2-3GPP-Obstructed', 22000)]:
                svctag = '500k' if svc == '500000' else 'U2'
                for qpol, ttl_val, pname in s3_qpols:
                    add_batch('S3-HW', f'S3-{svctag}-cap256-{pname}', pname, 1, 'depthwise_int8-s2419',
                              5, svc, s3_stream_idx, qpolicy=qpol, capacity=256,
                              stream_group=64, stream_interval_ms=1500, ttl_ms=ttl_val, horizon_ms=h_ms)
                for qpol, ttl_val, pname in [(0, 0, 'FIFO'), (2, 3000, 'Priority-pushout-TTL')]:
                    add_batch('S3-HW', f'S3-{svctag}-cap64-{pname}', pname, 1, 'depthwise_int8-s2419',
                              5, svc, s3_stream_idx, qpolicy=qpol, capacity=64,
                              stream_group=64, stream_interval_ms=1500, ttl_ms=ttl_val, horizon_ms=h_ms)

            # S4a-HW: Physical Fire multi-rate sweep (1M, 2M, 10M)
            fire_all = list(range(64))
            for svc, rtag in [('1000000', '1M'), ('2000000', '2M'), ('10000000', '10M')]:
                add_batch('S4a-HW', f'S4a-{rtag}-Full', 'Full', 1, 'bnn-s2419', 2, svc, fire_all, full_flag=True)
                add_batch('S4a-HW', f'S4a-{rtag}-DW-INT8-Preemptive', 'DW-INT8-Preemptive-w16-to-256',
                          1, 'depthwise_int8-s2419', 5, svc, fire_all)
                add_batch('S4a-HW', f'S4a-{rtag}-DW-INT8-Contig', 'DW-INT8-Contig-g0-b05',
                          1, 'depthwise_int8-s2419', 11, svc, fire_all)

            # S4b-HW: Physical M4 Obstacle (62 frames)
            obs_all = list(range(62))
            add_batch('S4b-HW', 'M4-500k-Full', 'Full', 2, 'bnn-s2420', 2, '500000', obs_all, full_flag=True)
            add_batch('S4b-HW', 'M4-500k-Raster', 'Raster', 2, 'bnn-s2420', 1, '500000', obs_all)
            add_batch('S4b-HW', 'M4-500k-DW-INT8-w256', 'DW-INT8-w256', 2, 'depthwise_int8-s2421', 0, '500000', obs_all)
            add_batch('S4b-HW', 'M4-500k-DW-INT8-Preemptive', 'DW-INT8-Preemptive-w16-to-256',
                      2, 'depthwise_int8-s2421', 5, '500000', obs_all)
            add_batch('S4b-HW', 'M4-500k-DW-INT8-Contig', 'DW-INT8-Contig-g0-b05',
                      2, 'depthwise_int8-s2421', 11, '500000', obs_all)
            add_batch('S4b-HW', 'M4-U2-DW-INT8-Preemptive', 'DW-INT8-Preemptive-w16-to-256',
                      2, 'depthwise_int8-s2421', 5, 'U2-3GPP-Obstructed', obs_all)
            add_batch('S4b-HW', 'M4-U2-DW-INT8-Contig', 'DW-INT8-Contig-g0-b05',
                      2, 'depthwise_int8-s2421', 11, 'U2-3GPP-Obstructed', obs_all)

        # 5. Upload & compile DPDK binaries once on .52 (relay) and .53 (sender)
        remote_common = f'/tmp/tn2-p3-{time.monotonic_ns()}'
        src_files = [
            'r_socket_wire_v2.h', 'tilenic_stage2_io.h', 'tilenic_stage2_common.h',
            'tilenic_stage2_dispatch.h', 'tilenic_stage2_dpu.c', 'tilenic_stage2_relay.c',
            'tilenic_trace_service.h', 'tilenic_loss_arq.h', 'tilenic_queue_overflow.h',
            'tilenic_schedule.h', 'tilenic_model_identity.h', 'scorer_family.c',
            'scorer_family.h', 'scorer_family_api.c', 'pipeline_dispatch.h', 'otx2_legacy_msix.c',
        ]

        build_meta = {}
        initial_snaps = {}
        conns = {n: ssh_connect(n, pw) for n in (52, 53)}
        try:
            for n in (52, 53):
                c = conns[n]
                ssh_run(c, 'rm -rf /tmp/tn2-b2-* /tmp/tn2-p3-* || true', pw, sudo=True, timeout_s=30)
                sf = c.open_sftp()
                for sub in (remote_common, f'{remote_common}/source', f'{remote_common}/source/src', f'{remote_common}/source/scripts'):
                    sf.mkdir(sub)
                for fn in src_files:
                    sf.put(str(src_stage / 'src' / fn), f'{remote_common}/source/src/{fn}')
                sf.put(str(src_stage / 'scripts/build_tilenic_stage2_dpdk.py'), f'{remote_common}/source/scripts/build_tilenic_stage2_dpdk.py')
                sf.close()
                (work / 'lifecycle_b2.py').write_text(LIFECYCLE_B2_PY)
                sf = c.open_sftp()
                sf.put(str(work / 'lifecycle_b2.py'), f'{remote_common}/lifecycle_b2.py')
                sf.close()

                log_progress(stage='dpu_build_start', node=n)
                ssh_run(c, f'cd {shlex.quote(remote_common + "/source")} && python3 scripts/build_tilenic_stage2_dpdk.py --output build --node {n} 2>&1', timeout_s=240)
                app = 'tilenic_stage2_dpu' if n == 53 else 'tilenic_stage2_relay'
                sf = c.open_sftp()
                bmeta = json.loads(sf.open(f'{remote_common}/source/build/{app}.build.json').read().decode())
                sf.close()
                build_meta[str(n)] = dict(elapsed_seconds=bmeta['elapsed_seconds'], warnings=bmeta['warnings'], app=app)
                log_progress(stage='dpu_build_done', node=n, **build_meta[str(n)])

                snap_out, _ = ssh_run(c, f'python3 {shlex.quote(remote_common + "/lifecycle_b2.py")} inspect {shlex.quote(remote_common)} {n}', pw, sudo=True, timeout_s=30)
                initial_snaps[str(n)] = json.loads(snap_out)
                require(initial_snaps[str(n)]['drivers']['0002:02:00.0'] == 'octeontx2-nicpf', f'node {n} eth0 not octeontx2-nicpf')
                require(initial_snaps[str(n)]['huge']['hugepages-2048kB']['nr_hugepages'] == 0, f'node {n} 2M hugepages nonzero')

            c53 = conns[53]
            sf53 = c53.open_sftp()
            for arch, minfo in models.items():
                sf53.put(str(minfo['path']), f'{remote_common}/{arch}.bin')
            sf53.put(str(u2_path), f'{remote_common}/U2-3GPP-Obstructed.txt')
            sf53.close()

            # 6. Execute physical batches sequentially with guaranteed DPU restoration
            batch_results = {}
            for b_idx, batch in enumerate(batches):
                bid = batch['batch_id']
                m_info = models[batch['model']]
                spec_sha = hashlib.sha256(json.dumps(dict(
                    cases=batch['cases'],
                    model=m_info['sha256'],
                    service=batch['service'],
                    stream_group=batch['stream_group'],
                    stream_interval_ms=batch['stream_interval_ms'],
                    ttl_ms=batch['ttl_ms'],
                    horizon_ms=batch['horizon_ms'],
                ), sort_keys=True).encode()).hexdigest()
                ckpt_path = args.checkpoint_dir / f'{bid}.json'
                if not args.smoke_only and not args.no_resume and ckpt_path.is_file():
                    try:
                        ckpt_doc = json.loads(ckpt_path.read_text())
                        res_doc = ckpt_doc.get('result', {})
                        if ckpt_doc.get('spec_sha') == spec_sha and res_doc.get('passed') is True:
                            batch_results[bid] = res_doc
                            log_progress(stage='batch_resumed', index=f'{b_idx + 1}/{len(batches)}', batch_id=bid)
                            continue
                    except Exception:
                        pass

                rem = f'{remote_common}/{bid}'
                imgs = m1_images if batch['task'] == 1 else m4_images
                pred = predictors[batch['task']]
                log_progress(
                    stage='batch_start', index=f'{b_idx + 1}/{len(batches)}',
                    group=batch['group_tag'], batch_id=bid, label=batch['label'],
                    task=batch['task'], service=batch['service'], frames=len(batch['cases']),
                )

                bdir = work / 'batches' / bid
                bdir.mkdir(parents=True, exist_ok=True)
                write_jobs(bdir / 'jobs.txt', batch['cases'])
                cfg = dict(
                    batch_id=bid,
                    rate_bps=batch['rate_bps'],
                    trace=batch['trace'],
                    model=dict(sha256=m_info['sha256'], crc32=m_info['crc32']),
                    stream_group=batch['stream_group'],
                    stream_interval_ms=batch['stream_interval_ms'],
                    ttl_ms=batch['ttl_ms'],
                    horizon_ms=batch['horizon_ms'],
                )
                (bdir / 'native-config.json').write_text(json.dumps(cfg, indent=2) + '\n')

                for n in (52, 53):
                    c = conns[n]
                    sf = c.open_sftp()
                    sf.mkdir(rem)
                    sf.symlink(f'{remote_common}/source', f'{rem}/source')
                    sf.put(str(bdir / 'jobs.txt'), f'{rem}/jobs.txt')
                    sf.put(str(bdir / 'native-config.json'), f'{rem}/native-config.json')
                    if n == 53:
                        sf.symlink(f'{remote_common}/{batch["model"]}.bin', f'{rem}/model.bin')
                        if batch['trace']:
                            sf.symlink(f'{remote_common}/U2-3GPP-Obstructed.txt', f'{rem}/trace.txt')
                    sf.close()

                unit = 'tn2p3-' + hashlib.sha256(rem.encode()).hexdigest()[:12]
                started = []
                receiver = None
                restoration_ok = {52: False, 53: False}
                batch_err = None
                records = []
                recv_res = None
                rx_errs = []

                try:
                    receiver = B2Receiver(
                        batch['cases'], imgs, pred,
                        ('192.168.0.2', 23993), ('192.168.0.52', 23992),
                    ).start()

                    for n in (52, 53):
                        c = conns[n]
                        ssh_run(
                            c,
                            f'systemd-run --unit={shlex.quote(unit)} --property=RuntimeMaxSec=900 --property=TimeoutStopSec=60 --property=KillMode=mixed '
                            f'python3 {shlex.quote(remote_common + "/lifecycle_b2.py")} run {shlex.quote(rem)} {n}',
                            pw, sudo=True, timeout_s=30,
                        )
                        started.append(n)
                        deadline = time.monotonic() + 50
                        while True:
                            lout, _ = ssh_run(c, f'cat {shlex.quote(rem + "/native.log")} 2>/dev/null || true', timeout_s=15)
                            if '"ready":true' in lout:
                                break
                            if time.monotonic() > deadline:
                                lstate, _ = ssh_run(c, f'systemctl status {shlex.quote(unit)} --no-pager || true; cat {shlex.quote(rem + "/lifecycle.json")} 2>/dev/null || true', timeout_s=15)
                                raise RuntimeError(f'DPU {n} readiness timeout for {bid}\nLOG:{lout[-1000:]}\nSTATE:{lstate[-1000:]}')
                            time.sleep(0.2)

                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as app_sock:
                        app_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
                        app_sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4 * 1024 * 1024)
                        app_sock.bind(('192.168.0.2', 0))

                        def send_submit_frame(case):
                            f = case['frame']
                            tiles = imgs[case['image']].reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 768)
                            pkts = [encode(header(case, SUBMIT, t, t), tiles[t].tobytes()) for t in range(256)]
                            started_ns = time.monotonic_ns()
                            retries = 0
                            got_ready = False
                            saw_origin_ns = None
                            while True:
                                attempt_start_ns = time.monotonic_ns()
                                if retries == 0:
                                    started_ns = attempt_start_ns
                                for k in range(256):
                                    app_sock.sendto(pkts[(k + retries * 37) & 255], ('192.168.0.53', 23992))
                                    if (k & 3) == 3:
                                        t_wait = time.perf_counter_ns() + 40_000
                                        while time.perf_counter_ns() < t_wait:
                                            pass
                                got_ack = False
                                ack_dead = time.monotonic() + 0.035
                                while time.monotonic() < ack_dead:
                                    app_sock.settimeout(max(0.001, ack_dead - time.monotonic()))
                                    try:
                                        raw, _ = app_sock.recvfrom(2048)
                                        h, _ = decode(raw)
                                        if h['run'] == case['run'] and h['session'] == case['session']:
                                            if h['kind'] == ACK and h['tile'] == 254 and h['rank'] == 254 and h['frame'] == 0:
                                                saw_origin_ns = time.monotonic_ns()
                                            elif h['frame'] == f:
                                                if h['kind'] == READY:
                                                    got_ready = True
                                                    got_ack = True
                                                    break
                                                if h['kind'] == ACK and h['tile'] == 255:
                                                    if h['attempt'] == 1:
                                                        started_ns = attempt_start_ns
                                                    got_ack = True
                                                    break
                                    except socket.timeout:
                                        break
                                if got_ack:
                                    break
                                retries += 1
                                if retries > 20:
                                    raise RuntimeError(f'{bid} frame {f} SUBMIT ACK timeout after {retries} attempts')
                            return pkts, started_ns, retries, got_ready, saw_origin_ns

                        if batch['stream_group'] > 1:
                            # Preload all stream frames first, synchronize on ACK(254,254) origin, then collect READY
                            retries_list = []
                            saw_origin = None
                            early_readys = set()
                            for case in batch['cases']:
                                _, _, r_cnt, gr, o_ns = send_submit_frame(case)
                                retries_list.append(r_cnt)
                                if o_ns is not None:
                                    saw_origin = o_ns
                                if gr:
                                    early_readys.add(case['frame'])
                            if saw_origin is None:
                                o_dead = time.monotonic() + 0.025
                                while time.monotonic() < o_dead:
                                    app_sock.settimeout(max(0.001, o_dead - time.monotonic()))
                                    try:
                                        raw, _ = app_sock.recvfrom(2048)
                                        h, _ = decode(raw)
                                        if h['run'] == run_id and h['session'] == batch['cases'][0]['session']:
                                            if h['kind'] == ACK and h['tile'] == 254 and h['rank'] == 254:
                                                saw_origin = time.monotonic_ns()
                                                break
                                            if h['kind'] == READY:
                                                early_readys.add(h['frame'])
                                    except socket.timeout:
                                        break
                            if saw_origin is None:
                                saw_origin = time.monotonic_ns()

                            interval_ns = batch['stream_interval_ms'] * 1_000_000
                            for f_i, r_cnt in enumerate(retries_list):
                                records.append(dict(
                                    frame=f_i,
                                    submitted_ns=saw_origin + f_i * interval_ns,
                                    submit_retries=r_cnt,
                                ))

                            n_frames = len(batch['cases'])
                            max_stream_s = (n_frames * batch['stream_interval_ms'] / 1000.0) + (batch['horizon_ms'] / 1000.0) + 45.0
                            stream_dead = time.monotonic() + max_stream_s
                            last_ready_t = time.monotonic() if early_readys else None
                            while len(early_readys) < n_frames and time.monotonic() < stream_dead:
                                app_sock.settimeout(0.5)
                                try:
                                    raw, _ = app_sock.recvfrom(2048)
                                    h, _ = decode(raw)
                                    if h['kind'] == READY and h['run'] == run_id and h['session'] == batch['cases'][0]['session']:
                                        early_readys.add(h['frame'])
                                        last_ready_t = time.monotonic()
                                except socket.timeout:
                                    if last_ready_t is not None and (time.monotonic() - last_ready_t) >= 2.0:
                                        break
                            require(len(early_readys) >= 1, f'{bid} stream READY timeout (got {len(early_readys)}/{n_frames})')
                        else:
                            for case in batch['cases']:
                                f = case['frame']
                                pkts, started_ns, retries, got_ready, _ = send_submit_frame(case)
                                if not got_ready:
                                    wait_dead = time.monotonic() + 30.0
                                    last_probe = time.monotonic()
                                    while time.monotonic() < wait_dead:
                                        app_sock.settimeout(0.5)
                                        try:
                                            raw, _ = app_sock.recvfrom(2048)
                                            h, _ = decode(raw)
                                            if h['kind'] == READY and h['run'] == case['run'] and h['session'] == case['session'] and h['frame'] == f:
                                                got_ready = True
                                                break
                                        except socket.timeout:
                                            if time.monotonic() - last_probe >= 10.0:
                                                app_sock.sendto(pkts[255], ('192.168.0.53', 23992))
                                                last_probe = time.monotonic() - 7.0
                                    if not got_ready:
                                        raise RuntimeError(f'{bid} frame {f} READY timeout after {retries} submit retries')
                                records.append(dict(frame=f, submitted_ns=started_ns, submit_retries=retries))

                    recv_res = receiver.close()
                    receiver = None

                    for n in (53, 52):
                        c = conns[n]
                        deadline = time.monotonic() + 65
                        while True:
                            lc_raw, _ = ssh_run(c, f'cat {shlex.quote(rem + "/lifecycle.json")} 2>/dev/null || true', timeout_s=15)
                            if lc_raw.strip():
                                lc = json.loads(lc_raw)
                                if lc.get('restored') is True:
                                    restoration_ok[n] = True
                                    break
                                if lc.get('restore_error'):
                                    jout, _ = ssh_run(
                                        c, f'journalctl -u {shlex.quote(unit)} -n 60 --no-pager || true',
                                        pw, sudo=True, timeout_s=20,
                                    )
                                    raise RuntimeError(
                                        f"{bid} node {n} restore_error: {lc['restore_error']}\nJOURNAL:\n{jout[-2000:]}"
                                    )
                            if time.monotonic() > deadline:
                                jout, _ = ssh_run(
                                    c, f'journalctl -u {shlex.quote(unit)} -n 60 --no-pager || true',
                                    pw, sudo=True, timeout_s=20,
                                )
                                raise RuntimeError(f'{bid} node {n} restoration timeout: {lc_raw[-800:]}\nJOURNAL:\n{jout[-2000:]}')
                            time.sleep(0.3)

                except Exception as exc:
                    batch_err = f'{type(exc).__name__}: {exc}'
                    if receiver is not None:
                        rx_errs = list(receiver.errors)
                        try:
                            receiver.close()
                        except Exception:
                            pass
                finally:
                    logs_by_node = {}
                    for n in reversed(started):
                        c = conns[n]
                        if not restoration_ok.get(n):
                            try:
                                cleanup_py = (
                                    "import json,subprocess\n"
                                    "from pathlib import Path\n"
                                    f"subprocess.run(['systemctl','stop',{unit!r}],check=False)\n"
                                    f"p=Path({(rem + '/lifecycle.json')!r})\n"
                                    "s=json.loads(p.read_text()) if p.exists() else {}\n"
                                    f"if s and not s.get('restored'): subprocess.run(['python3',{(remote_common + '/lifecycle_b2.py')!r},'restore',{rem!r},{str(n)!r}],check=True)\n"
                                )
                                ssh_run(c, f'python3 -c {shlex.quote(cleanup_py)}', pw, sudo=True, timeout_s=80)
                            except Exception as rexc:
                                jtail = ''
                                try:
                                    jtail, _ = ssh_run(
                                        c, f'journalctl -u {shlex.quote(unit)} -n 60 --no-pager || true',
                                        pw, sudo=True, timeout_s=20,
                                    )
                                except Exception:
                                    pass
                                batch_err = (batch_err or '') + f' | restore node {n} err: {rexc} | journal: {jtail[-1500:]}'
                        try:
                            sf = c.open_sftp()
                            lc = json.loads(sf.open(f'{rem}/lifecycle.json').read().decode())
                            restoration_ok[n] = bool(lc.get('restored'))
                            logs_by_node[n] = sf.open(f'{rem}/native.log').read().decode(errors='replace').splitlines()
                            sf.close()
                        except Exception as lexc:
                            batch_err = (batch_err or '') + f' | fetch log node {n} err: {lexc}'

                    if batch_err is not None:
                        log_progress(
                            stage='batch_error_diag', batch_id=bid, error=batch_err,
                            rx_errors=rx_errs, completed_frames=len(records),
                            node53_log_tail=logs_by_node.get(53, [])[-25:],
                            node52_log_tail=logs_by_node.get(52, [])[-25:],
                        )
                        raise RuntimeError(f'Batch {bid} failed: {batch_err}')
                    require(restoration_ok[52] and restoration_ok[53], f'{bid} restoration false')

                rates = u2_rates if batch['trace'] else [batch['rate_bps']]
                bin_ns = u2_bin_ns if batch['trace'] else 300_000_000_000
                audited = audit_phase3_batch(
                    logs_by_node[53], logs_by_node[52], recv_res, batch['cases'], imgs,
                    models[batch['model']]['path'], fam_lib, coord_lib, rates, bin_ns, pred, records,
                    stream_group=batch['stream_group'],
                    stream_interval_ms=batch['stream_interval_ms'],
                    ttl_ms=batch['ttl_ms'],
                    horizon_ms=batch['horizon_ms'],
                )
                batch_results[bid] = dict(
                    batch_id=bid, group_tag=batch['group_tag'], label=batch['label'],
                    task=batch['task'], model=batch['model'], policy=batch['policy'],
                    service=batch['service'], stream_group=batch['stream_group'],
                    stream_interval_ms=batch['stream_interval_ms'], ttl_ms=batch['ttl_ms'],
                    capacity=batch['cases'][0]['capacity'], qpolicy=batch['cases'][0]['queue_policy'],
                    restoration=restoration_ok, **audited,
                )
                if not args.smoke_only:
                    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    ckpt_tmp = args.checkpoint_dir / f'.{bid}.{os.getpid()}.tmp'
                    ckpt_tmp.write_text(json.dumps(dict(spec_sha=spec_sha, result=batch_results[bid]), indent=2) + '\n')
                    os.replace(ckpt_tmp, ckpt_path)
                s = audited['summary']
                log_progress(
                    stage='batch_done', batch_id=bid, tp=s['tp'], fp=s['fp'],
                    j20_mean_ms=round(s['j20_mean_ms'], 2), j20_median_ms=round(s['j20_median_ms'], 2),
                    pos_tiles_mean=round(s['pos_tiles_mean'], 2),
                    max_replay_err=audited['max_replay_error'],
                    queue_summary=audited.get('queue_summary'),
                    restored=restoration_ok,
                )
                for n in (52, 53):
                    ssh_run(conns[n], f'rm -rf {shlex.quote(rem)}', pw, sudo=True, timeout_s=30)

            # 7. Final 12/12 hardware baseline restoration check
            final_snaps = {}
            all_restored = True
            for n in (52, 53):
                snap_out, _ = ssh_run(conns[n], f'python3 {shlex.quote(remote_common + "/lifecycle_b2.py")} inspect {shlex.quote(remote_common)} {n}', pw, sudo=True, timeout_s=30)
                cur = json.loads(snap_out)
                init = initial_snaps[str(n)]
                match_flags = dict(
                    drivers=cur['drivers'] == init['drivers'],
                    overrides=cur['overrides'] == init['overrides'],
                    huge=cur['huge'] == init['huge'],
                    vfs=cur['vfs'] == init['vfs'],
                    sso_quota=cur['sso_quota'] == init['sso_quota'],
                    allocation=cur['allocation'] == init['allocation'],
                    echo=cur['echo'] == init['echo'],
                    eth0_addr=cur['eth0'][0]['address'] == init['eth0'][0]['address'],
                    eth0_mtu=cur['eth0'][0]['mtu'] == init['eth0'][0]['mtu'],
                    eth0_up=('UP' in cur['eth0'][0]['flags']) == ('UP' in init['eth0'][0]['flags']),
                    eth0_lower_up=('LOWER_UP' in cur['eth0'][0]['flags']) == ('LOWER_UP' in init['eth0'][0]['flags']),
                    fec=cfg_fec_tokens(cur['fec']) == cfg_fec_tokens(init['fec']),
                )
                ok = all(match_flags.values())
                all_restored = all_restored and ok
                final_snaps[str(n)] = dict(matched_initial=ok, checks=match_flags, fec_detail=dict(before=init['fec'], after=cur['fec']))
                require(ok, f'Final baseline mismatch on node {n}: {match_flags}')

        finally:
            for n, c in conns.items():
                try:
                    ssh_run(c, f'rm -rf {shlex.quote(remote_common)} || true', pw, sudo=True, timeout_s=30)
                except Exception:
                    pass
                try:
                    c.close()
                except Exception:
                    pass

        # 8. Merge archived Phase 2 500k/U2 Fire physical batches if available for S4a/S4c tables
        phys_fire_batches = {k: v for k, v in batch_results.items() if k.startswith('S4a-')}
        if PHASE2_JSON.is_file():
            p2 = json.loads(PHASE2_JSON.read_text())
            for k in ('B2-1-M1-500k-Full', 'B2-4-M1-500k-DW-INT8-Preemptive', 'B2-5-M1-500k-DW-INT8-Contig',
                      'B2-6-M2-U2-DW-INT8-Preemptive', 'B2-7-M2-U2-DW-INT8-Contig'):
                if k in p2.get('batches', {}):
                    phys_fire_batches[k] = p2['batches'][k]
        phys_obs_batches = {k: v for k, v in batch_results.items() if k.startswith('M4-')}

        # 9. S4c Unclamped Matched-FPR Full calibration on RTX 4090 D
        s4c_doc = {} if args.only_fire_100k else run_s4c_calibration(
            predictors[1], predictors[2],
            fire_val_meta, fire_val_imgs, fire_meta, m1_images,
            obs_val_meta, obs_val_imgs, obs_meta, m4_images,
            phys_fire_batches, phys_obs_batches,
        )

        # 10. Paired tests for S3-HW, S4a-HW, S4b-HW
        paired_tests = {}
        if not args.smoke_only and not args.only_fire_100k:
            pairs = [
                ('S3-500k-cap256-PushoutTTL_vs_FIFO', 'S3-500k-cap256-Priority-pushout-TTL', 'S3-500k-cap256-FIFO'),
                ('S3-500k-cap256-PushoutTTL_vs_PrioTail', 'S3-500k-cap256-Priority-pushout-TTL', 'S3-500k-cap256-Priority-tail'),
                ('S3-U2-cap256-PushoutTTL_vs_FIFO', 'S3-U2-cap256-Priority-pushout-TTL', 'S3-U2-cap256-FIFO'),
                ('S3-U2-cap256-PushoutTTL_vs_PrioTail', 'S3-U2-cap256-Priority-pushout-TTL', 'S3-U2-cap256-Priority-tail'),
                ('S3-500k-cap64-PushoutTTL_vs_FIFO', 'S3-500k-cap64-Priority-pushout-TTL', 'S3-500k-cap64-FIFO'),
                ('S3-U2-cap64-PushoutTTL_vs_FIFO', 'S3-U2-cap64-Priority-pushout-TTL', 'S3-U2-cap64-FIFO'),
                ('S4a-1M-DW_Preempt_vs_Full', 'S4a-1M-DW-INT8-Preemptive', 'S4a-1M-Full'),
                ('S4a-1M-DW_Contig_vs_Full', 'S4a-1M-DW-INT8-Contig', 'S4a-1M-Full'),
                ('S4a-1M-DW_Contig_vs_DW_Preempt', 'S4a-1M-DW-INT8-Contig', 'S4a-1M-DW-INT8-Preemptive'),
                ('S4a-2M-DW_Preempt_vs_Full', 'S4a-2M-DW-INT8-Preemptive', 'S4a-2M-Full'),
                ('S4a-2M-DW_Contig_vs_Full', 'S4a-2M-DW-INT8-Contig', 'S4a-2M-Full'),
                ('S4a-2M-DW_Contig_vs_DW_Preempt', 'S4a-2M-DW-INT8-Contig', 'S4a-2M-DW-INT8-Preemptive'),
                ('S4a-10M-DW_Preempt_vs_Full', 'S4a-10M-DW-INT8-Preemptive', 'S4a-10M-Full'),
                ('S4a-10M-DW_Contig_vs_Full', 'S4a-10M-DW-INT8-Contig', 'S4a-10M-Full'),
                ('S4a-10M-DW_Contig_vs_DW_Preempt', 'S4a-10M-DW-INT8-Contig', 'S4a-10M-DW-INT8-Preemptive'),
                ('S4b-M4-500k-DW_Contig_vs_Full', 'M4-500k-DW-INT8-Contig', 'M4-500k-Full'),
                ('S4b-M4-500k-DW_Contig_vs_Raster', 'M4-500k-DW-INT8-Contig', 'M4-500k-Raster'),
                ('S4b-M4-500k-DW_Contig_vs_DW_w256', 'M4-500k-DW-INT8-Contig', 'M4-500k-DW-INT8-w256'),
                ('S4b-M4-500k-DW_Contig_vs_DW_Preempt', 'M4-500k-DW-INT8-Contig', 'M4-500k-DW-INT8-Preemptive'),
                ('S4b-M4-U2-DW_Contig_vs_DW_Preempt', 'M4-U2-DW-INT8-Contig', 'M4-U2-DW-INT8-Preemptive'),
            ]
            for name, a_id, b_id in pairs:
                paired_tests[name] = paired_compare_rows(batch_results[a_id]['rows'], batch_results[b_id]['rows'])

        # Organize Phase 3 document
        s3_summary = {
            k: {dk: dv for dk, dv in v.items() if dk != 'rows'}
            for k, v in batch_results.items() if v['group_tag'] == 'S3-HW'
        }
        s4a_summary = {
            k: {dk: dv for dk, dv in v.items() if dk != 'rows'}
            for k, v in phys_fire_batches.items()
        }
        s4b_summary = {
            k: {dk: dv for dk, dv in v.items() if dk != 'rows'}
            for k, v in batch_results.items() if v['group_tag'] == 'S4b-HW'
        }

        final_doc = dict(
            generated_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            smoke_only=args.smoke_only,
            topology='Host(GPU1,192.168.0.2)<--eth2_UDP-->DPU2(.53,DPDK_eth0+SSO)<--100GbE_Switch-->DPU1(.52,DPDK_eth0+SSO)<--eth2_UDP-->Host(Receiver:23993)',
            dpdk_builds=build_meta,
            gpu_warmup_ms=warm_times,
            all_restored=all_restored,
            restoration_audit=final_snaps,
            s3_hw=s3_summary,
            s4a_hw=s4a_summary,
            s4b_hw=s4b_summary,
            s4c_unclamped_matched_fpr=s4c_doc,
            paired_tests=paired_tests,
            batches=batch_results,
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(final_doc, indent=2) + '\n')

        # Emit stdout summary JSON without verbose per-frame rows if full run to keep GH log clean
        stdout_doc = dict(final_doc)
        if not args.smoke_only:
            stdout_doc['batches'] = {
                k: {bk: bv for bk, bv in v.items() if bk != 'rows'}
                for k, v in batch_results.items()
            }
        print('===TMC_PHASE3_JSON_BEGIN===', flush=True)
        print(json.dumps(stdout_doc, indent=2), flush=True)
        print('===TMC_PHASE3_JSON_END===', flush=True)

    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
