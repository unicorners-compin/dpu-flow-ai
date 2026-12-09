#!/usr/bin/env python3
"""IEEE TMC Phase 2 (B2): Real physical dual-DPU closed-loop hardware suite.

Topology (zero host VF/netdev mutation, compin-sdp-echo.service on .53 untouched):
  Host node02 (RTX 4090 D GPU 1, eno2 192.168.0.2)
    --[side 0: UDP over eth2 192.168.0.53:23992]--> DPU2 (.53, Sender, lcores 14-15, SSO + DPDK eth0)
    --[side 1: Physical 100GbE Switch, 0002:02:00.0]--> DPU1 (.52, Relay,  lcores 14-15, SSO + DPDK eth0)
    --[side 0: UDP over eth2 192.168.0.52:23992]--> Host node02 Stage2Receiver (GPU 1, 192.168.0.2:23993)

Strict safety & reversibility:
  - Forces CUDA_VISIBLE_DEVICES=1 (never touches GPU 0).
  - Never modifies $TILENIC_DATA_ROOT (read-only).
  - Never touches VF 0002:0f:00.2/.3 or 512MB hugepages or compin-sdp-echo.service.
  - Restores NIC/SSO drivers, eth0 MAC/MTU/FEC/UP, and 2MB hugepages after every batch
    and asserts after == before via SFTP-collected lifecycle receipts and final inspect.
"""
import argparse
import collections
import csv
import ctypes
import hashlib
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
import zlib
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '1')

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get('TILENIC_DATA_ROOT', './data'))
DEFAULT_OUT = Path(os.environ.get('TILENIC_OUT_DIR', './artifacts')) / 'phase2-b2-physical.json'

DATA_WIRE_BYTES = 866
CTRL_WIRE_BYTES = 98
ALARM_THRESHOLD = 0.80

sys.path.insert(0, str(REPO_ROOT / 'scripts'))
from run_tilenic_redesign_stage2 import sha, write_jobs  # noqa: E402
from tilenic_stage2_wire import (  # noqa: E402
    SUBMIT, DATA, ACK, NACK, STOP, END, END_ACK, EXPIRED, READY,
    END_BODY, encode, decode, header, require,
)
from tilenic_stage2_reference import trace_deadline, cluster_key, mix64  # noqa: E402
from tilenic_redesign_reference import permutation, select  # noqa: E402
from tilenic_stage2_receiver import Stage2Receiver, checkpoint_predictor  # noqa: E402

# ---------------------------------------------------------------------------
# Patched C sources staged into an isolated temporary build dir (never mutating repo/data)
# ---------------------------------------------------------------------------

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
struct tn2_spec {uint32_t run,session,frame;unsigned task,mode,policy,percent,host,episode;int queue_policy;unsigned capacity;uint64_t seed,cluster,phase;};
struct tn2_options {const char *jobs,*model,*sha,*crc,*trace,*front,*back,*peer_front,*peer_back;uint64_t rate,horizon,rev_stop_seed;unsigned rev_stop_loss_pct;};
static inline struct tn2_options tn2_options(int argc,char **argv){
 struct tn2_options o={0};o.horizon=UINT64_C(60000000000);
 for(int i=1;i<argc;i+=2){if(i+1>=argc)tn2_fail("missing option value");const char *k=argv[i],*v=argv[i+1];
  if(!strcmp(k,"--jobs"))o.jobs=v;else if(!strcmp(k,"--model"))o.model=v;else if(!strcmp(k,"--sha"))o.sha=v;else if(!strcmp(k,"--crc"))o.crc=v;
  else if(!strcmp(k,"--trace"))o.trace=v;else if(!strcmp(k,"--rate"))o.rate=strtoull(v,NULL,10);
  else if(!strcmp(k,"--front"))o.front=v;else if(!strcmp(k,"--back"))o.back=v;else if(!strcmp(k,"--peer-front"))o.peer_front=v;else if(!strcmp(k,"--peer-back"))o.peer_back=v;
  else if(!strcmp(k,"--horizon-ms"))o.horizon=strtoull(v,NULL,10)*UINT64_C(1000000);
  else if(!strcmp(k,"--rev-stop-loss-pct"))o.rev_stop_loss_pct=(unsigned)strtoul(v,NULL,10);
  else if(!strcmp(k,"--rev-stop-seed"))o.rev_stop_seed=strtoull(v,NULL,10);
  else tn2_fail("unknown option");
 }
 if(!o.jobs||!o.front||!o.back||!o.peer_front||!o.peer_back||(!o.trace&&!o.rate)||!o.horizon||o.rev_stop_loss_pct>=100)tn2_fail("incomplete runtime options");return o;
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
static struct tn2_event tn2_events[150000];static unsigned tn2_event_count;
static inline void tn2_record(const char *type,uint64_t ns,unsigned frame,unsigned tile,unsigned rank,unsigned attempt,unsigned bits,unsigned known,unsigned wire,uint64_t deadline,uint64_t extra){
 if(tn2_event_count>=150000)tn2_fail("event capacity");tn2_events[tn2_event_count++]=(struct tn2_event){type,ns,deadline,extra,frame,tile,rank,attempt,bits,known,wire};
}
static inline void tn2_flush_events(void){for(unsigned i=0;i<tn2_event_count;i++){struct tn2_event *e=&tn2_events[i];printf("{\"type\":\"%s\",\"ns\":%" PRIu64 ",\"frame\":%u,\"tile\":%u,\"rank\":%u,\"attempt\":%u,\"bits\":%u,\"known\":%u,\"wire_bytes\":%u,\"deadline_ns\":%" PRIu64 ",\"extra\":%" PRIu64 "}\n",e->type,e->ns,e->frame,e->tile,e->rank,e->attempt,e->bits,e->known,e->wire,e->deadline,e->extra);}tn2_event_count=0;}
#endif
"""

PATCHED_IO_H = r"""#ifndef TILENIC_STAGE2_IO_H
#define TILENIC_STAGE2_IO_H
/* Hybrid physical v2 transport for zero-host-mutation closed-loop B2:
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

PATCHED_DPU_C = r"""/* TileNIC v2 sender with hybrid eth2 UDP + DPDK 100GbE + SSO eventdev + TN_CONTIG. */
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
 while(base<count){unsigned group=specs[base].queue_policy>=0?4:1;if(base+group>count)tn2_fail("four-frame episode incomplete");
  struct tn_queue queue;unsigned cancellations=0;
  if(group==4){if(tn_queue_init(&queue,(unsigned)specs[base].queue_policy,specs[base].capacity))tn2_fail("episode queue");for(unsigned i=base;i<base+4;i++)if(specs[i].episode!=specs[base].episode||specs[i].queue_policy!=specs[base].queue_policy||specs[i].phase!=specs[base].phase||specs[i].mode)tn2_fail("episode metadata mismatch");}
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
   }
   now=tn2_now();uint64_t local=now-origin;
   for(unsigned i=base;i<base+group;i++){struct frame *f=&frames[i];
    if(local>=o.horizon)f->expired=1;
    if(f->collected!=256)continue;
    while(f->submitted<256){unsigned tile=f->schedule.permutation[f->submitted];if(f->spec.host&&!f->host_seen[tile])break;if(tn2_dispatch_submit(&f->jobs[tile]))break;f->submitted++;}
   }
   struct score_job *j;
   while((j=tn2_dispatch_done())){struct frame *f=j->owner;unsigned i=(unsigned)(f-frames);if(i<base||i>=base+group||j!=&f->jobs[j->tile]||tn_complete(&f->schedule,j->tile,j->score))tn2_fail("completion identity");f->completed++;uint32_t bits;memcpy(&bits,&j->score,4);now=tn2_now();tn2_record("score",now,i,j->tile,0,0,bits,1,0,0,j->cpu_ns);
    if(group==4&&!f->stop&&!f->expired){unsigned evicted;int admitted=tn_queue_admit(&queue,(i-base)*256+j->tile,j->score,now,now,&evicted);if(admitted<0)tn2_fail("queue admission");tn2_record(admitted?"queue_admit":"queue_tail",now,i,j->tile,0,0,bits,1,0,0,evicted==UINT_MAX?UINT64_MAX:evicted);}
   }
   if(group==4){for(unsigned q=0;q<queue.count;){unsigned owner=base+queue.entries[q].id/256;if(frames[owner].stop||frames[owner].expired){tn2_record("queue_cancel",tn2_now(),owner,queue.entries[q].id%256,0,0,0,0,0,0,0);queue.entries[q]=queue.entries[--queue.count];cancellations++;}else q++;}
    if(queue.offered!=queue.admitted+queue.tail_drop_count||queue.count+cancellations+queue.committed+queue.pushout_evict_count!=queue.admitted)tn2_fail("queue mass balance");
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
    }
    if(group==4)printf("{\"type\":\"queue_summary\",\"episode\":%u,\"offered\":%" PRIu64 ",\"admitted\":%" PRIu64 ",\"tail\":%" PRIu64 ",\"pushout\":%" PRIu64 ",\"committed\":%" PRIu64 ",\"cancelled\":%u}\n",specs[base].episode,queue.offered,queue.admitted,queue.tail_drop_count,queue.pushout_evict_count,queue.committed,cancellations);
    break;
   }
   int chosen=-1;unsigned kind=TN2_DATA,rank=0,tile=0,attempt=0;
   for(unsigned i=base;i<base+group;i++){struct frame *f=&frames[i];if(f->end_acked)continue;
    unsigned all_acked=f->initial_ranks==256;for(unsigned r=0;r<f->initial_ranks;r++)if(f->spec.mode&&!f->acked[r])all_acked=0;
    int finished=f->stop||f->expired||(f->completed==256&&(group==4?!queue_has(&queue,i-base):(f->initial_ranks==256&&(!f->spec.mode||all_acked))));
    if(finished&&(!f->end_sent||now>=f->end_retry)){chosen=(int)i;kind=f->end_sent?f->end_kind:(f->expired?TN2_EXPIRED:TN2_END);break;}
   }
   if(chosen<0&&group==4){int id=tn_queue_peek(&queue);if(id>=0){chosen=(int)(base+(unsigned)id/256);tile=(unsigned)id%256;rank=frames[chosen].initial_ranks;if(tn_queue_commit(&queue,(unsigned)id))tn2_fail("queue commitment");}}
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
import json,os,signal,subprocess,sys,time
from pathlib import Path
if not __debug__:
 raise RuntimeError('Device verification requires assertions; do not use Python -O or -OO')
ROOT=Path(sys.argv[2]);NODE=int(sys.argv[3]);PCI=Path('/sys/bus/pci/devices')
NIC='0002:02:00.0';SSO='0002:04:00.0'
POOL=Path('/run/compin-b2-'+ROOT.name+'-2m');HP=Path('/sys/kernel/mm/hugepages/hugepages-2048kB')
STATE=ROOT/'lifecycle.json';child=None

def cmd(*a):return subprocess.check_output(a,text=True,stderr=subprocess.STDOUT,timeout=40).strip()
def driver(n):return (PCI/n/'driver').resolve().name if (PCI/n/'driver').exists() else None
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
  assert driver(n) in (None,'vfio-pci'),(n,driver(n))
  bind(n,s['before']['drivers'][n] if s['before']['drivers'][n]!='vfio-pci' else None)
  (PCI/n/'driver_override').write_text(s['before']['overrides'][n] or '\n')
 if NIC in s['bound']:
  for _ in range(30):
   if Path('/sys/class/net/eth0').exists():break
   time.sleep(0.1)
  old=s['before']['eth0'][0]
  cmd('ip','link','set','eth0','address',old['address']);cmd('ip','link','set','eth0','mtu',str(old['mtu']))
  fec=next(x.split(':',1)[1].lower().split() for x in s['before']['fec'].splitlines() if x.startswith('Configured FEC encodings:'))
  cmd('ethtool','--set-fec','eth0','encoding',*fec);cmd('ip','link','set','eth0','up' if 'UP' in old['flags'] else 'down')
 if POOL.is_mount():
  assert not list(POOL.iterdir()),'Retain unexpected hugepage files for inspection'
  cmd('umount',str(POOL))
 if POOL.exists():POOL.rmdir()
 if s.get('pool_allocated'):
  assert int((HP/'nr_hugepages').read_text())==s['pages'];(HP/'nr_hugepages').write_text(str(s['before']['huge'][HP.name]['nr_hugepages']))
 if NIC in s['bound'] and 'LOWER_UP' in s['before']['eth0'][0]['flags']:
  dead=time.monotonic()+15
  while time.monotonic()<dead:
   cur=[x for x in json.loads(cmd('ip','-j','addr','show','eth0')) if x.get('ifname')=='eth0']
   if cur and 'LOWER_UP' in cur[0]['flags']:break
   time.sleep(0.25)
 time.sleep(2)
 after=snap();s['after']=after
 for k in ['drivers','overrides','huge','vfs','sso_quota','allocation','echo']:assert after[k]==s['before'][k],('baseline mismatch',k)
 for key in ['address','mtu']:
  assert after['eth0'][0][key]==s['before']['eth0'][0][key],key
 assert ('UP' in after['eth0'][0]['flags'])==('UP' in s['before']['eth0'][0]['flags'])
 assert ('LOWER_UP' in after['eth0'][0]['flags'])==('LOWER_UP' in s['before']['eth0'][0]['flags'])
 assert after['fec']==s['before']['fec']
 s['restored']=True;save(s)

assert os.geteuid()==0 and cmd('hostname')==('DPU2' if NODE==53 else 'DPU1')
if sys.argv[1]=='inspect':
 print(json.dumps(snap(),indent=2));sys.exit()
if sys.argv[1]=='restore':
 s=json.loads(STATE.read_text());assert not s.get('pid') or not Path('/proc/'+str(s['pid'])).exists();restore(s);sys.exit()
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
 if NODE==53:
  args+=['--model',str(ROOT/'model.bin'),'--sha',config['model']['sha256'],'--crc',config['model']['crc32']]
  args+=['--trace',str(ROOT/'trace.txt')] if config.get('trace') else ['--rate',str(config['rate_bps'])]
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
 s.pop('pid',None);save(s);restore(s)
"""


# ---------------------------------------------------------------------------
# Host receiver with optional Idempotent-STOP-20ms retransmission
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
                if probability > 0.8 and not s['alarm']:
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
# Utilities, SSH helpers, statistical tests, and independent audit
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
    import numpy as np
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
    import numpy as np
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
    import numpy as np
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


def rev_stop_drop(seed: int, ckey: int, frame: int, attempt: int, pct: int) -> int:
    if pct <= 0:
        return 0
    draw = mix64(seed ^ ckey ^ (frame << 16) ^ attempt)
    return int((draw * 100) < (pct << 64))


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
    import numpy as np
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
    import numpy as np
    pos = [r for r in rows if r['label'] == 1]
    neg = [r for r in rows if r['label'] == 0]
    tp = [r['warning_ms'] for r in pos if r['alarm']]
    j = [min(r['warning_ms'], horizon_ms) if r['alarm'] else horizon_ms for r in pos]
    excess = [r['transmitted_ranks'] - r['tiles_at_alarm'] for r in pos if r['alarm'] and r['tiles_at_alarm'] is not None]
    out = dict(
        frames=len(rows),
        positive=len(pos),
        negative=len(neg),
        tp=len(tp),
        fn=len(pos) - len(tp),
        fp=sum(1 for r in neg if r['alarm']),
        tn=sum(1 for r in neg if not r['alarm']),
        tpr=float(len(tp) / len(pos)) if pos else None,
        fpr=float(sum(1 for r in neg if r['alarm']) / len(neg)) if neg else None,
        tp_mean_ms=float(np.mean(tp)) if tp else None,
        tp_median_ms=float(np.median(tp)) if tp else None,
        tp_p90_ms=float(np.percentile(tp, 90)) if tp else None,
        j20_mean_ms=float(np.mean(j)) if j else None,
        j20_median_ms=float(np.median(j)) if j else None,
        pos_tiles_mean=float(np.mean([r['transmitted_ranks'] for r in pos])) if pos else None,
        tp_tiles_mean=float(np.mean([r['transmitted_ranks'] for r in pos if r['alarm']])) if tp else None,
        all_tiles_mean=float(np.mean([r['transmitted_ranks'] for r in rows])),
        bytes_tx_mean=float(np.mean([r['transmitted_ranks'] * DATA_WIRE_BYTES for r in rows])),
        bytes_saved_vs_full_pct=float(100.0 * (1.0 - np.mean([r['transmitted_ranks'] for r in rows]) / 256.0)),
        excess_tiles_after_alarm_mean=float(np.mean(excess)) if excess else None,
        completion_ms_mean=float(np.mean([r['completion_ms'] for r in rows])),
        completion_ms_p90=float(np.percentile([r['completion_ms'] for r in rows], 90)),
        window0_ready_ms_median=float(np.median([r['window0_ready_ns'] / 1e6 for r in rows])),
        worker_score_cpu_ms_median=float(np.median([r['worker_score_cpu_ns'] / 1e6 for r in rows])),
        stop_attempts_mean_pos=float(np.mean([r['stop_attempts'] for r in pos])) if pos else None,
    )
    return out


def audit_b2_batch(sender_lines, relay_lines, receivers, cases, images, model_path,
                   fam_lib, coord_lib, rates, bin_ns, predictor, host_submissions,
                   rev_stop_pct=0, rev_stop_seed=0):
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
    contig_orders = {}
    score_cache = {}
    for f, c in specs.items():
        if c['policy'] in (1, 2, 6, 9, 10):
            a = np.zeros(256, np.float32)
        else:
            if c['image'] not in score_cache:
                score_cache[c['image']] = score_frame_x86(fam_lib, model_path, images[c['image']])
            a = score_cache[c['image']]
        ref_bits[f] = a.view(np.uint32)
        if c['policy'] == 11:
            contig_orders[f] = contig_order_x86(coord_lib, a, 0.0, 0.5)

    scores = {f: {} for f in specs}
    committed = {f: set() for f in specs}
    rank_tiles = {f: {} for f in specs}
    attempts = {f: {} for f in specs}
    pending = None
    origin = None
    previous_emit = 0
    tx = []
    ref_frames = set()

    for e in sender:
        kind = e.get('type')
        if kind == 'episode_start':
            require(pending is None, 'episode reset with pending pkt')
            origin = e['ns']
            previous_emit = origin
        elif kind == 'score':
            f, t = e['frame'], e['tile']
            require(t not in scores[f] and e['bits'] == int(ref_bits[f][t]), f'score bit mismatch f={f} t={t}')
            scores[f][t] = (struct.unpack('<f', struct.pack('<I', e['bits']))[0], e['ns'])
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
                    if c['policy'] == 11:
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

    require(pending is None and ref_frames == set(specs), 'incomplete sender frames')

    ge = [r for r in relay if r.get('type') == 'ge_receive']
    require(len(ge) == len(tx), f'switch conservation mismatch tx={len(tx)} rx={len(ge)}')
    for emitted, recvd in zip(tx, ge):
        require(all(recvd[k] == emitted[k] for k in ('frame', 'tile', 'rank', 'attempt', 'wire_bytes')), 'switch tuple mismatch')
        require(recvd['extra'] == 0, 'unexpected GE loss in switch forward audit')

    # Verify reverse STOP loss log if active
    rev_stops = [r for r in relay if r.get('type') == 'rev_stop']
    first_stop_drops = 0
    if rev_stop_pct > 0:
        for rs in rev_stops:
            f = rs['frame']
            att = rs['attempt']
            exp_drop = rev_stop_drop(rev_stop_seed, specs[f]['cluster_key'], f, att, rev_stop_pct)
            require(rs['extra'] == exp_drop, f'rev_stop coin flip mismatch f={f} att={att}')
            if att == 1 and exp_drop == 1:
                first_stop_drops += 1
        stops_rx_sender = {(e['frame'], e['attempt']) for e in sender if e.get('type') == 'feedback' and e['extra'] == STOP}
        for rs in rev_stops:
            if rs['extra'] == 1:
                require((rs['frame'], rs['attempt']) not in stops_rx_sender, 'dropped STOP reached sender')
            else:
                require((rs['frame'], rs['attempt']) in stops_rx_sender, 'non-dropped STOP missing at sender')

    # Audit receiver frames & snapshots
    require(len(receivers) == len(specs), 'receiver frame count')
    replay_cache = {}
    snapshots = 0
    max_replay_err = 0.0
    rows = []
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
            ckey = (c['image'], sum(1 << t for t in ids))
            if ckey not in replay_cache:
                ch_in = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
                replay_cache[ckey] = float(predictor(ch_in, c))
            err = abs(replay_cache[ckey] - h['probability'])
            max_replay_err = max(max_replay_err, err)
            require(err < 1e-6, f'prediction replay error {err}')
            snapshots += 1
            if alarm_snap is None and h['probability'] > 0.8:
                alarm_snap = h
        first = next((h for h in s['history'] if h['probability'] > 0.8), None)
        require(s['alarm'] == bool(first), 'alarm mismatch')
        sub = submissions[f]
        start = next(e['ns'] for e in sender if e.get('type') == 'episode_start' and e['frame'] == f)
        rows.append(dict(
            frame=f,
            cluster=c['cluster'],
            label=c['label'],
            alarm=s['alarm'],
            warning_ms=(first['finished_ns'] - sub['submitted_ns']) / 1e6 if first else None,
            completion_ms=(s['end_ack_ns'] - sub['submitted_ns']) / 1e6,
            transmitted_ranks=s['transmitted_ranks'],
            tiles_at_alarm=len(alarm_snap['tile_ids']) if alarm_snap else None,
            stop_attempts=s.get('stop_attempts', 0),
            window0_ready_ns=max(scores[f][t][1] for t in (permutation(c['policy'], c['seed'] & 0xffffffff or 1)[:16] if c['policy'] == 5 else range(256))) - start,
            worker_score_cpu_ns=sum(e['extra'] for e in sender if e.get('type') == 'score' and e['frame'] == f),
            submit_retries=sub.get('submit_retries', 0),
        ))

    cpu = [e for e in sender if e.get('type') == 'cpu_summary']
    require(len(cpu) == 1, 'missing cpu_summary')
    return dict(
        passed=True,
        frames=len(cases),
        wire_data_packets=len(tx),
        snapshots=snapshots,
        max_replay_error=float(max_replay_err),
        switch_first_rtt_ns=ready_ev['switch_first_rtt_ns'],
        switch_warm_median_rtt_ns=ready_ev['switch_warm_median_rtt_ns'],
        cpu_summary=cpu[0],
        rev_stop_events=len(rev_stops),
        rev_stop_drops=sum(r['extra'] for r in rev_stops),
        first_stop_drops=first_stop_drops,
        summary=summarize_rows(rows),
        rows=rows,
    )


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def main():
    global np
    import numpy as np
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()

    pw = os.environ.get('DPU_SSH_PASSWORD', '')
    if not pw:
        raise RuntimeError('DPU_SSH_PASSWORD required')

    # 1. GPU 1 exclusivity + CUDA deterministic setup
    apps_gpu1 = subprocess.check_output(
        ['nvidia-smi', '--id=1', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    if apps_gpu1:
        raise RuntimeError(f'GPU 1 busy: {apps_gpu1}')
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'unexpected CUDA count')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)

    # Check lab maintenance API
    lab = json.loads(urllib.request.urlopen('http://192.168.0.2:8240/api/status', timeout=4).read().decode())
    require(lab.get('active') is None, f"Lab status active={lab.get('active')}")

    # 2. Load frozen Fire test dataset, models, trace, and warm GPU predictor
    fire_dir = DATA_ROOT / 'results/issue-24/artifacts/model-selection-20261021'
    fire_meta = [r for r in json.loads((fire_dir / 'selection.json').read_text()) if r['split'] == 'test']
    require(len(fire_meta) == 64 and collections.Counter(r['label'] for r in fire_meta) == {0: 32, 1: 32}, 'fire cohort')
    m1_images = np.load(DATA_ROOT / 'results/issue-24/artifacts/tilenic-redesign-20261106/stage1-attempt04/m1-images.npy')
    require(m1_images.shape == (64, 256, 256, 3), 'm1 shape')
    for i, r in enumerate(fire_meta):
        require(hashlib.sha256(m1_images[i].tobytes()).hexdigest() == r['canvas_sha256'], f'fire sha {i}')
    m1_images.setflags(write=False)

    freeze_w = json.loads((fire_dir / 'physical-freeze.json').read_text())['weights']
    models = {}
    for arch in ('bnn-s2419', 'depthwise_int8-s2419'):
        mp = fire_dir / f'{arch}.bin'
        raw = mp.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        require(h == freeze_w[arch], f'model hash mismatch {arch}')
        models[arch] = dict(path=mp, sha256=h, crc32=f'{zlib.crc32(raw):08x}')

    u2_path = DATA_ROOT / 'results/issue-24/artifacts/tilenic-redesign-20261106/stage23-runtime-cpu-20261106/prepared/traces/U2-3GPP-Obstructed.txt'
    require(sha(u2_path) == '09ca6cf0072f893b2f11d707aa798d2960143570d669103b9c230415a43f8c78', 'U2 trace hash')
    u2_tokens = u2_path.read_text().split()
    u2_bin_ns = int(u2_tokens[2])
    u2_rates = [int(x) for x in u2_tokens[3:]]
    require(len(u2_rates) == int(u2_tokens[1]), 'U2 trace count')

    teacher_pt = fire_dir / 'teacher.pt'
    work = Path(tempfile.mkdtemp(prefix='tmc-b2-host-'))
    os.environ['YOLO_CONFIG_DIR'] = str(work / 'yolo-cfg')
    (work / 'yolo-cfg').mkdir(parents=True, exist_ok=True)
    predictor = checkpoint_predictor(1, teacher_pt, 'cuda:0')
    warm_times = []
    dummy = np.zeros((3, 256, 256), np.float32)
    for _ in range(10):
        t0 = time.monotonic_ns()
        predictor(dummy, {})
        warm_times.append((time.monotonic_ns() - t0) / 1e6)
    log_progress(stage='gpu_warmed', gpu=torch.cuda.get_device_name(0), warm_median_ms=float(statistics.median(warm_times[2:])))

    fam_lib, coord_lib = build_host_libs(work)

    # Pick deterministic rev_stop_seed whose empirical first-STOP drop count at 20% over the 32 pos frames is in [5, 8]
    pos_frames = [(i, fire_meta[i]['cluster'], cluster_key(fire_meta[i]['cluster'])) for i in range(64) if fire_meta[i]['label'] == 1]
    rev_stop_seed = 0x53544F5020261114
    for offset in range(256):
        cand = 0x53544F5020261114 + offset
        drops = sum(rev_stop_drop(cand, ck, idx, 1, 20) for idx, _, ck in pos_frames)
        if 5 <= drops <= 8:
            rev_stop_seed = cand
            expected_drops = drops
            break
    else:
        expected_drops = sum(rev_stop_drop(rev_stop_seed, ck, idx, 1, 20) for idx, _, ck in pos_frames)
    log_progress(stage='rev_stop_seed_selected', seed=hex(rev_stop_seed), expected_first_drops_on_32_pos=expected_drops)

    # Prepare isolated staged C source tree
    src_stage = work / 'staged-src'
    shutil.copytree(REPO_ROOT / 'src', src_stage / 'src')
    shutil.copytree(REPO_ROOT / 'scripts', src_stage / 'scripts')
    (src_stage / 'src/tilenic_schedule.h').write_text(PATCHED_SCHEDULE_H)
    (src_stage / 'src/tilenic_stage2_common.h').write_text(PATCHED_COMMON_H)
    (src_stage / 'src/tilenic_stage2_io.h').write_text(PATCHED_IO_H)
    (src_stage / 'src/tilenic_stage2_dpu.c').write_text(PATCHED_DPU_C)
    (src_stage / 'src/tilenic_stage2_relay.c').write_text(PATCHED_RELAY_C)

    # Build batch list
    run_id = 0x544D4332
    batches = []

    def add_batch(bid, label, model_name, policy, service, indices, rev_pct=0, idem_stop_ms=0, full_flag=False):
        cases = []
        sess = (int.from_bytes(hashlib.sha256(bid.encode()).digest()[:4], 'big') & 0x7FFFFFFF) or 1
        for f_idx, m1_idx in enumerate(indices):
            sample = fire_meta[m1_idx]
            cl = sample['cluster']
            phase = 0 if service.isdigit() else (int.from_bytes(hashlib.sha256((service + '\0' + cl).encode()).digest()[:8], 'big') % 2901) * 20_000_000
            seed = int.from_bytes(hashlib.sha256(f'GE241106\0{cl}\0{0}'.encode()).digest()[:8], 'big')
            cases.append(dict(
                frame=f_idx, image=m1_idx, cluster=cl, label=sample['label'],
                canvas_sha256=sample['canvas_sha256'], task=1, run=run_id, session=sess,
                mode=0, policy=policy, percent=0, host=0, episode=f_idx, queue_policy=-1,
                capacity=0, seed=seed, cluster_key=cluster_key(cl), phase_ns=phase, full=full_flag,
            ))
        batches.append(dict(
            batch_id=bid, label=label, model=model_name, policy=policy, service=service,
            rate_bps=int(service) if service.isdigit() else None,
            trace=str(u2_path) if service == 'U2-3GPP-Obstructed' else None,
            rev_stop_loss_pct=rev_pct, rev_stop_seed=rev_stop_seed if rev_pct else 0,
            idempotent_stop_ms=idem_stop_ms, cases=cases,
        ))

    smoke_idx = [next(i for i, r in enumerate(fire_meta) if r['label'] == 1),
                 next(i for i, r in enumerate(fire_meta) if r['label'] == 0)]
    smoke_idx += [next(i for i, r in enumerate(fire_meta) if r['label'] == 1 and i not in smoke_idx),
                  next(i for i, r in enumerate(fire_meta) if r['label'] == 0 and i not in smoke_idx)]
    all_idx = list(range(64))

    add_batch('B2-0-smoke-4f', 'Smoke-4f-DW-INT8-Preemptive', 'depthwise_int8-s2419', 5, '2000000', smoke_idx)
    if not args.smoke_only:
        add_batch('B2-1-M1-500k-Full', 'Full', 'bnn-s2419', 2, '500000', all_idx, full_flag=True)
        add_batch('B2-2-M1-500k-BNN-Preemptive', 'BNN-Preemptive-w16-to-256', 'bnn-s2419', 5, '500000', all_idx)
        add_batch('B2-3-M1-500k-DW-INT8-w256', 'DW-INT8-w256', 'depthwise_int8-s2419', 0, '500000', all_idx)
        add_batch('B2-4-M1-500k-DW-INT8-Preemptive', 'DW-INT8-Preemptive-w16-to-256', 'depthwise_int8-s2419', 5, '500000', all_idx)
        add_batch('B2-5-M1-500k-DW-INT8-Contig', 'DW-INT8-Contig-g0-b05', 'depthwise_int8-s2419', 11, '500000', all_idx)
        add_batch('B2-6-M2-U2-DW-INT8-Preemptive', 'DW-INT8-Preemptive-w16-to-256', 'depthwise_int8-s2419', 5, 'U2-3GPP-Obstructed', all_idx)
        add_batch('B2-7-M2-U2-DW-INT8-Contig', 'DW-INT8-Contig-g0-b05', 'depthwise_int8-s2419', 11, 'U2-3GPP-Obstructed', all_idx)
        add_batch('B2-8-M1-500k-RevStopLoss20-SingleSTOP', 'RevStopLoss20-Single-STOP', 'depthwise_int8-s2419', 5, '500000', all_idx, rev_pct=20, idem_stop_ms=0)
        add_batch('B2-9-M1-500k-RevStopLoss20-IdempotentSTOP20ms', 'RevStopLoss20-Idempotent-STOP-20ms', 'depthwise_int8-s2419', 5, '500000', all_idx, rev_pct=20, idem_stop_ms=20)

    # 3. Upload & compile DPDK binaries once on .52 (relay) and .53 (sender)
    remote_common = f'/tmp/tn2-b2-{time.monotonic_ns()}'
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
            ssh_run(c, 'rm -rf /tmp/tn2-b2-* || true', pw, sudo=True, timeout_s=30)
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
            bout, _ = ssh_run(c, f'cd {shlex.quote(remote_common + "/source")} && python3 scripts/build_tilenic_stage2_dpdk.py --output build --node {n} 2>&1', timeout_s=240)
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

        # Upload models & trace once into remote_common
        c53 = conns[53]
        sf53 = c53.open_sftp()
        for arch, minfo in models.items():
            sf53.put(str(minfo['path']), f'{remote_common}/{arch}.bin')
        sf53.put(str(u2_path), f'{remote_common}/U2-3GPP-Obstructed.txt')
        sf53.close()

        # 4. Execute each physical batch strictly sequentially with guaranteed restoration
        batch_results = {}
        for batch in batches:
            bid = batch['batch_id']
            rem = f'{remote_common}/{bid}'
            log_progress(stage='batch_start', batch_id=bid, label=batch['label'], service=batch['service'], frames=len(batch['cases']))

            bdir = work / 'batches' / bid
            bdir.mkdir(parents=True, exist_ok=True)
            write_jobs(bdir / 'jobs.txt', batch['cases'])
            m_info = models[batch['model']]
            cfg = dict(
                batch_id=bid,
                rate_bps=batch['rate_bps'],
                trace=batch['trace'],
                model=dict(sha256=m_info['sha256'], crc32=m_info['crc32']),
                rev_stop_loss_pct=batch['rev_stop_loss_pct'],
                rev_stop_seed=batch['rev_stop_seed'],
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

            unit = 'tn2b2-' + hashlib.sha256(rem.encode()).hexdigest()[:12]
            started = []
            receiver = None
            restoration_ok = {52: False, 53: False}
            batch_err = None
            records = []
            recv_res = None

            rx_errs = []
            try:
                receiver = B2Receiver(
                    batch['cases'], m1_images, predictor,
                    ('192.168.0.2', 23993), ('192.168.0.52', 23992),
                    idempotent_stop_interval_ns=batch['idempotent_stop_ms'] * 1_000_000,
                ).start()

                for n in (52, 53):
                    c = conns[n]
                    ssh_run(
                        c,
                        f'systemd-run --unit={shlex.quote(unit)} --property=RuntimeMaxSec=900 --property=TimeoutStopSec=30 --property=KillMode=mixed '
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
                    for case in batch['cases']:
                        f = case['frame']
                        tiles = m1_images[case['image']].reshape(16, 16, 16, 16, 3).transpose(0, 2, 1, 3, 4).reshape(256, 768)
                        pkts = [encode(header(case, SUBMIT, t, t), tiles[t].tobytes()) for t in range(256)]
                        started_ns = time.monotonic_ns()
                        retries = 0
                        got_ready = False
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
                                    raw, peer = app_sock.recvfrom(2048)
                                    h, _ = decode(raw)
                                    if h['run'] == case['run'] and h['session'] == case['session'] and h['frame'] == f:
                                        if h['kind'] == READY:
                                            got_ready = True
                                            got_ack = True
                                            break
                                        if h['kind'] == ACK:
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
                        if not got_ready:
                            wait_dead = time.monotonic() + 30.0
                            last_probe = time.monotonic()
                            while time.monotonic() < wait_dead:
                                app_sock.settimeout(0.5)
                                try:
                                    raw, peer = app_sock.recvfrom(2048)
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

                # Wait for clean exit & restoration on both DPUs
                for n in (53, 52):
                    c = conns[n]
                    deadline = time.monotonic() + 50
                    while True:
                        lc_raw, _ = ssh_run(c, f'cat {shlex.quote(rem + "/lifecycle.json")} 2>/dev/null || true', timeout_s=15)
                        if lc_raw.strip():
                            lc = json.loads(lc_raw)
                            if lc.get('restored') is True:
                                restoration_ok[n] = True
                                break
                        if time.monotonic() > deadline:
                            raise RuntimeError(f'{bid} node {n} restoration timeout: {lc_raw[-800:]}')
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
                            ssh_run(c, f'python3 -c {shlex.quote(cleanup_py)}', pw, sudo=True, timeout_s=60)
                        except Exception as rexc:
                            batch_err = (batch_err or '') + f' | restore node {n} err: {rexc}'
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
                        stage='batch_error_diag',
                        batch_id=bid,
                        error=batch_err,
                        rx_errors=rx_errs,
                        completed_frames=len(records),
                        last_record=records[-1] if records else None,
                        node53_log_tail=logs_by_node.get(53, [])[-25:],
                        node52_log_tail=logs_by_node.get(52, [])[-25:],
                    )
                    raise RuntimeError(f'Batch {bid} failed: {batch_err}')
                require(restoration_ok[52] and restoration_ok[53], f'{bid} restoration false')

            # Audit batch independently
            rates = u2_rates if batch['trace'] else [batch['rate_bps']]
            bin_ns = u2_bin_ns if batch['trace'] else 300_000_000_000
            audited = audit_b2_batch(
                logs_by_node[53], logs_by_node[52], recv_res, batch['cases'], m1_images,
                models[batch['model']]['path'], fam_lib, coord_lib, rates, bin_ns, predictor, records,
                rev_stop_pct=batch['rev_stop_loss_pct'], rev_stop_seed=batch['rev_stop_seed'],
            )
            batch_results[bid] = dict(
                batch_id=bid, label=batch['label'], model=batch['model'], policy=batch['policy'],
                service=batch['service'], rev_stop_loss_pct=batch['rev_stop_loss_pct'],
                idempotent_stop_ms=batch['idempotent_stop_ms'], restoration=restoration_ok,
                **audited,
            )
            s = audited['summary']
            log_progress(
                stage='batch_done', batch_id=bid, tp=s['tp'], fp=s['fp'],
                j20_mean_ms=round(s['j20_mean_ms'], 2), j20_median_ms=round(s['j20_median_ms'], 2),
                pos_tiles_mean=round(s['pos_tiles_mean'], 2),
                switch_warm_us=round(audited['switch_warm_median_rtt_ns'] / 1e3, 2),
                restored=restoration_ok,
            )
            # Clean remote batch dir immediately so /tmp stays tiny
            for n in (52, 53):
                ssh_run(conns[n], f'rm -rf {shlex.quote(rem)}', pw, sudo=True, timeout_s=30)

        # Final verification that both DPUs match exact initial baseline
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
                fec=cur['fec'] == init['fec'],
            )
            ok = all(match_flags.values())
            all_restored = all_restored and ok
            final_snaps[str(n)] = dict(matched_initial=ok, checks=match_flags)
            require(ok, f'Final baseline mismatch on node {n}: {match_flags}')

        # Paired statistical tests across full B2 cohorts
        paired_tests = {}
        if not args.smoke_only:
            def row_j20(r):
                return min(r['warning_ms'], 20000.0) if r['alarm'] else 20000.0

            def compare(b_a, b_b, label_key):
                ra = {r['frame']: r for r in batch_results[b_a]['rows']}
                rb = {r['frame']: r for r in batch_results[b_b]['rows']}
                pos_diffs = [row_j20(ra[f]) - row_j20(rb[f]) for f in sorted(ra) if ra[f]['label'] == 1]
                pos_tiles = [ra[f]['transmitted_ranks'] - rb[f]['transmitted_ranks'] for f in sorted(ra) if ra[f]['label'] == 1]
                all_comp = [ra[f]['completion_ms'] - rb[f]['completion_ms'] for f in sorted(ra)]
                fp_a = [ra[f]['alarm'] for f in sorted(ra) if ra[f]['label'] == 0]
                fp_b = [rb[f]['alarm'] for f in sorted(rb) if rb[f]['label'] == 0]
                tp_a = [ra[f]['alarm'] for f in sorted(ra) if ra[f]['label'] == 1]
                tp_b = [rb[f]['alarm'] for f in sorted(rb) if rb[f]['label'] == 1]
                paired_tests[label_key] = dict(
                    j20_diff=paired_bootstrap(pos_diffs),
                    j20_wilcoxon=wilcoxon_two_sided(pos_diffs),
                    pos_tiles_diff=paired_bootstrap(pos_tiles),
                    completion_diff=paired_bootstrap(all_comp),
                    mcnemar_tp=mcnemar_exact(tp_a, tp_b),
                    mcnemar_fp=mcnemar_exact(fp_a, fp_b),
                )

            compare('B2-4-M1-500k-DW-INT8-Preemptive', 'B2-1-M1-500k-Full', 'M1_DW_Preempt_vs_Full')
            compare('B2-4-M1-500k-DW-INT8-Preemptive', 'B2-2-M1-500k-BNN-Preemptive', 'M1_DW_Preempt_vs_BNN_Preempt')
            compare('B2-4-M1-500k-DW-INT8-Preemptive', 'B2-3-M1-500k-DW-INT8-w256', 'M1_DW_Preempt_vs_DW_w256')
            compare('B2-5-M1-500k-DW-INT8-Contig', 'B2-1-M1-500k-Full', 'M1_DW_Contig_vs_Full')
            compare('B2-5-M1-500k-DW-INT8-Contig', 'B2-4-M1-500k-DW-INT8-Preemptive', 'M1_DW_Contig_vs_DW_Preempt')
            compare('B2-7-M2-U2-DW-INT8-Contig', 'B2-6-M2-U2-DW-INT8-Preemptive', 'M2_U2_DW_Contig_vs_DW_Preempt')
            compare('B2-9-M1-500k-RevStopLoss20-IdempotentSTOP20ms', 'B2-8-M1-500k-RevStopLoss20-SingleSTOP', 'M1_RevStop20_Idempotent_vs_Single')

        final_doc = dict(
            generated_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            topology='Host(GPU1,192.168.0.2)<--eth2_UDP-->DPU2(.53,DPDK_eth0+SSO)<--100GbE_Switch-->DPU1(.52,DPDK_eth0+SSO)<--eth2_UDP-->Host(Receiver:23993)',
            dpdk_builds=build_meta,
            gpu_warmup_ms=float(statistics.median(warm_times[2:])),
            rev_stop_seed=hex(rev_stop_seed),
            all_restored=all_restored,
            restoration_audit=final_snaps,
            paired_tests=paired_tests,
            batches=batch_results,
        )

        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(final_doc, indent=2) + '\n')

        # Print stdout JSON (omit raw per-frame rows from stdout if needed, wait ~60 batches * 64 rows is ~100 KB well indented)
        print('===TMC_PHASE2_JSON_BEGIN===', flush=True)
        print(json.dumps(final_doc, indent=2), flush=True)
        print('===TMC_PHASE2_JSON_END===', flush=True)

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
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
