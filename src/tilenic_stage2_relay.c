/* Receiver-boundary GE: every DATA has already consumed sender wire service. */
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
   if(side==1&&h->kind==TN2_DATA){unsigned rank=ntohs(h->rank),attempt=ntohs(h->attempt);int lost=tn_ge_next(&ge[f],rank,attempt);if(lost<0)tn2_fail("GE attempt sequence");job->lost=(unsigned)lost;
    uint64_t received_ns=tn2_now();tn2_record("ge_receive",received_ns,f,ntohs(h->tile),rank,attempt,0,(unsigned)!lost,(unsigned)size+66,0,(unsigned)lost);
    if(specs[f].mode){
     /* Immediate feedback. Only sender applies last_emit +20ms backoff. */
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
