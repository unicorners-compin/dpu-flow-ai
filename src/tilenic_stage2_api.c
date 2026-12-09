/* Host-only test adapter. No DPDK, NIC, GPU, socket, or device access. */
#include "tilenic_trace_service.h"
#include "tilenic_loss_arq.h"
#include "tilenic_queue_overflow.h"
#include <stdlib.h>
struct tn_test_trace { struct tn_trace trace; struct tn_trace_link link; uint64_t *storage; };
void *ts_open(const uint64_t *rates,size_t bins,uint64_t bin_ns,uint64_t phase) {
    if (!rates||!bins||bins>1000000||!bin_ns) return NULL;
    struct tn_test_trace *p=calloc(1,sizeof(*p)); if (!p) return NULL;
    p->storage=malloc(bins*sizeof(uint64_t)); if (!p->storage) { free(p); return NULL; }
    memcpy(p->storage,rates,bins*sizeof(uint64_t));
    p->trace=(struct tn_trace){p->storage,bins,bin_ns,phase};tn_trace_link_init(&p->link,0);return p;
}
void ts_close(void *ptr) { struct tn_test_trace *p=ptr; if(p){free(p->storage);free(p);} }
int ts_deadline(void *ptr,uint64_t start,uint64_t bits,uint64_t *end) {struct tn_test_trace *p=ptr;return tn_trace_deadline(&p->trace,start,bits,end);}
int ts_commit(void *ptr,uint64_t now,unsigned bytes) {struct tn_test_trace *p=ptr;return tn_trace_commit(&p->link,&p->trace,now,bytes);}
int ts_finish(void *ptr,uint64_t now) {return tn_trace_finish(&((struct tn_test_trace*)ptr)->link,now);}
uint64_t ts_due(void *ptr) {return ((struct tn_test_trace*)ptr)->link.deadline_ns;}
void *ge_open(uint64_t seed,uint64_t cluster,unsigned percent) {struct tn_ge *p=malloc(sizeof(*p));if(p&&tn_ge_init(p,seed,cluster,percent)){free(p);return NULL;}return p;}
void ge_close(void *p) {free(p);}
int ge_next(void *p,unsigned rank,uint32_t attempt) {return tn_ge_next(p,rank,attempt);}
void *arq_open(unsigned mode,unsigned n,unsigned window) {struct tn_arq *p=malloc(sizeof(*p));if(p&&tn_arq_init(p,mode,n,window)){free(p);return NULL;}return p;}
void arq_close(void *p) {free(p);}
int arq_choose(void *p,uint64_t ns) {return tn_arq_choose(p,ns);}
int arq_begin(void *p,unsigned rank,uint64_t ns) {return tn_arq_begin(p,rank,ns);}
int arq_receive(void *p,unsigned rank,uint64_t ns,int lost) {return tn_arq_receive(p,rank,ns,lost);}
uint32_t arq_attempt(void *p,unsigned rank) {return rank<256?((struct tn_arq*)p)->attempts[rank]:0;}
uint64_t arq_due(void *p,unsigned rank) {return rank<256?((struct tn_arq*)p)->due_ns[rank]:0;}
int arq_received(void *p,unsigned rank) {return rank<256?((struct tn_arq*)p)->received[rank]:0;}
int arq_delivered(void *p,unsigned rank) {return rank<256?((struct tn_arq*)p)->delivered[rank]:0;}
uint64_t arq_release(void *p,unsigned rank) {return rank<256?((struct tn_arq*)p)->release_ns[rank]:0;}
void *queue_open(unsigned policy,unsigned capacity) {struct tn_queue *p=malloc(sizeof(*p));if(p&&tn_queue_init(p,policy,capacity)){free(p);return NULL;}return p;}
void queue_close(void *p) {free(p);}
int queue_admit(void *p,unsigned id,float score,uint64_t ready,uint64_t now,unsigned *evicted) {return tn_queue_admit(p,id,score,ready,now,evicted);}
int queue_peek(void *p) {return tn_queue_peek(p);}
int queue_commit(void *p,unsigned id) {return tn_queue_commit(p,id);}
void queue_counts(void *p,uint64_t *out) {struct tn_queue *q=p;out[0]=q->count;out[1]=q->offered;out[2]=q->admitted;out[3]=q->tail_drop_count;out[4]=q->pushout_evict_count;out[5]=q->committed;}
