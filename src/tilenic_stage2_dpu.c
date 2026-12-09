/* TileNIC v2 sender. CPU loopback and DPDK backends share this state machine. */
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
 for(unsigned i=0;i<count;i++){struct frame *f=&frames[i];f->spec=specs[i];if(tn_init(&f->schedule,f->spec.policy,(uint32_t)f->spec.seed? (uint32_t)f->spec.seed:1))tn2_fail("policy init");for(unsigned t=0;t<256;t++)f->jobs[t]=(struct score_job){f,t,0,0};}
 tn2_dispatch_init();
#ifdef TN_STAGE2_DPDK
 unsigned worker=rte_get_next_lcore(rte_lcore_id(),1,0);fprintf(stderr,"TN2_INIT launch scorer current=%u target=%u\n",rte_lcore_id(),worker);if(rte_eal_remote_launch(score_worker,NULL,worker))tn2_fail("eventdev worker launch");
#else
 pthread_t worker;if(pthread_create(&worker,NULL,pthread_worker,NULL))tn2_fail("CPU worker launch");
#endif
 puts("{\"ready\":true,\"role\":\"sender\"}");
 unsigned base=0;uint64_t started=tn2_now(),coordinator_started=cpu_now(),reference_cpu_total=0;
 while(base<count){unsigned group=specs[base].queue_policy>=0?4:1;if(base+group>count)tn2_fail("four-frame episode incomplete");
  struct tn_queue queue;unsigned cancellations=0;
  if(group==4){if(tn_queue_init(&queue,(unsigned)specs[base].queue_policy,specs[base].capacity))tn2_fail("episode queue");for(unsigned i=base;i<base+4;i++)if(specs[i].episode!=specs[base].episode||specs[i].queue_policy!=specs[base].queue_policy||specs[i].phase!=specs[base].phase||specs[i].mode)tn2_fail("episode metadata mismatch");}
  struct tn_trace_link link;tn_trace_link_init(&link,0);uint64_t origin=0;uint8_t packet[832];unsigned packet_size=0,packet_frame=0,packet_kind=0,packet_rank=0,packet_tile=0,packet_bits=0,packet_known=0;
  for(;;){uint64_t now=tn2_now();if(now-started>((uint64_t)count*(o.horizon+UINT64_C(10000000000))))tn2_fail("sender runtime horizon");
   for(unsigned side=0;side<2;side++)for(unsigned burst=0;burst<32;burst++){
    uint8_t data[832];struct tn2_peer peer;int size=tn2_io_receive(&io,side,data,&peer);if(!size)break;if(tn2_validate(data,(unsigned)size))tn2_fail("v2 packet validation");struct tn2_header *h=(void*)data;unsigned frame=ntohl(h->frame);if(frame>=count||!tn2_matches(h,&specs[frame]))tn2_fail("v2 job identity");
    struct frame *f=&frames[frame];unsigned tile=ntohs(h->tile),rank=ntohs(h->rank),attempt=ntohs(h->attempt);
    if(side==0){if(frame<base||frame>=base+group)tn2_fail("input outside active episode");if(!origin){origin=tn2_now();tn2_record("episode_start",origin,base,0,0,0,0,0,0,0,group);}
     f->host_peer=peer;
     if(h->kind==TN2_SUBMIT){if(f->seen[tile]++)tn2_fail("duplicate input tile");memcpy(f->rgb[tile],h+1,768);f->collected++;}
     else if(h->kind==TN2_HOST_SCORE&&f->spec.host){if(f->host_seen[tile]++)tn2_fail("duplicate host score");uint32_t bits;memcpy(&bits,h+1,4);bits=ntohl(bits);memcpy(&f->host_scores[tile],&bits,4);if(!isfinite(f->host_scores[tile]))tn2_fail("host nonfinite score");}
     else tn2_fail("invalid front control");
    }else{
     tn2_record("feedback",now,frame,tile,rank,attempt,0,0,(unsigned)size+66,0,h->kind);
     if(h->kind==TN2_ACK||h->kind==TN2_NACK){
      if(!f->spec.mode||!attempt||rank>=f->initial_ranks||tile!=f->tile_for_rank[rank]||attempt>f->attempts[rank])tn2_fail("ACK identity");
      if(attempt==f->attempts[rank]){
       if(!f->last_emit_ns[rank])tn2_fail("feedback before attempt emission");
       if(h->kind==TN2_ACK){f->acked[rank]=1;f->retry_at[rank]=0;}
       else if(!f->acked[rank]){
        /* Relay responds immediately. Backoff is anchored to our emission, never feedback arrival. */
        f->retry_at[rank]=f->last_emit_ns[rank]+TN_ARQ_RTT_NS;
        tn2_record("retry_ready",now,frame,tile,rank,attempt,0,0,0,f->retry_at[rank],TN2_NACK);
       }
      }
     }
     else if(h->kind==TN2_STOP)f->stop=1;
     else if(h->kind==TN2_END_ACK){if(!f->end_sent||memcmp(h+1,&f->end_body,40))tn2_fail("END_ACK mismatch");f->end_acked=1;}
     else tn2_fail("invalid feedback kind");
    }
   }
   if(!origin){sched_yield();continue;}now=tn2_now();uint64_t local=now-origin;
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
   /* Control END occupies the SAME forward service as data; retries are billed. */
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
