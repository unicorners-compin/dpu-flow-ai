#ifndef TILENIC_STAGE2_COMMON_H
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
struct tn2_options {const char *jobs,*model,*sha,*crc,*trace,*front,*back,*peer_front,*peer_back;uint64_t rate,horizon;};
static inline struct tn2_options tn2_options(int argc,char **argv){
 struct tn2_options o={0};o.horizon=UINT64_C(60000000000);
 for(int i=1;i<argc;i+=2){if(i+1>=argc)tn2_fail("missing option value");const char *k=argv[i],*v=argv[i+1];
  if(!strcmp(k,"--jobs"))o.jobs=v;else if(!strcmp(k,"--model"))o.model=v;else if(!strcmp(k,"--sha"))o.sha=v;else if(!strcmp(k,"--crc"))o.crc=v;
  else if(!strcmp(k,"--trace"))o.trace=v;else if(!strcmp(k,"--rate"))o.rate=strtoull(v,NULL,10);
  else if(!strcmp(k,"--front"))o.front=v;else if(!strcmp(k,"--back"))o.back=v;else if(!strcmp(k,"--peer-front"))o.peer_front=v;else if(!strcmp(k,"--peer-back"))o.peer_back=v;
  else if(!strcmp(k,"--horizon-ms"))o.horizon=strtoull(v,NULL,10)*UINT64_C(1000000);else tn2_fail("unknown option");
 }
 if(!o.jobs||!o.front||!o.back||!o.peer_front||!o.peer_back||(!o.trace&&!o.rate)||!o.horizon)tn2_fail("incomplete runtime options");return o;
}
static inline unsigned tn2_read_specs(const char *path,struct tn2_spec *out){
 FILE *f=fopen(path,"r");if(!f)tn2_fail("jobs open");unsigned n=0;char line[512];
 while(fgets(line,sizeof(line),f)){if(n==64)tn2_fail("too many frames");struct tn2_spec *s=&out[n];char tail;
 int fields=sscanf(line,"%u %u %u %u %u %u %u %u %u %d %u %" SCNu64 " %" SCNu64 " %" SCNu64 " %c",&s->run,&s->session,&s->frame,&s->task,&s->mode,&s->policy,&s->percent,&s->host,&s->episode,&s->queue_policy,&s->capacity,&s->seed,&s->cluster,&s->phase,&tail);
 if(fields!=14||s->frame!=n||!s->run||!s->session||s->task<1||s->task>2||s->mode>2||s->policy>10||s->host>1||s->queue_policy< -1||s->queue_policy>2||s->episode>65535)tn2_fail("invalid frozen job");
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
