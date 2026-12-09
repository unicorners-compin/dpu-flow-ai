#ifndef PIPELINE_DISPATCH_H
#define PIPELINE_DISPATCH_H
/* Same eventdev path for replicas and stages. A shared job pointer crosses
 * queues; activation bytes remain in per-job shared memory until completion. */
#include <rte_eventdev.h>
#include <rte_pause.h>
#include <rte_eal.h>
#include <string.h>
#include <stdio.h>
struct tile_dispatch {unsigned workers,first_workers;int event,started;};
struct tile_task {void *ptr;struct rte_event ev;};
static void dispatch_map(struct tile_dispatch *d,unsigned first){
 if(first>=d->workers)rte_exit(1,"invalid stage allocation\n");
 if(d->started)rte_event_dev_stop(0);
 for(unsigned p=0;p<=d->workers;p++){
  int n=rte_event_port_unlink(0,p,NULL,0);if(n<0)rte_exit(1,"unlink failed\n");
  while(rte_event_port_unlinks_in_progress(0,p)>0)rte_pause();
  uint8_t qs[2];unsigned nq=1;
  qs[0]=!p?2:(first&&p>first?1:0);
  /* Link the unused stage queue as well; no work is submitted there in replication. */
  if(!first&&p==d->workers){qs[1]=1;nq=2;}
  if(rte_event_port_link(0,p,qs,NULL,nq)!=(int)nq)rte_exit(1,"stage link failed\n");
 }
 d->first_workers=first;
 if(rte_event_dev_start(0))rte_exit(1,"event start failed\n");d->started=1;
}
static void dispatch_init(struct tile_dispatch *d,unsigned workers,int event){
 memset(d,0,sizeof(*d));d->workers=workers;d->event=event;
 struct rte_event_dev_info info={0};
 if(!event||rte_event_dev_count()!=1||rte_event_dev_info_get(0,&info)||strcmp(info.driver_name,"event_octeontx2")||info.max_event_ports<workers+1||info.max_event_queues<3)rte_exit(1,"expected hardware SSO resources\n");
 struct rte_event_dev_config c={0};c.nb_event_queues=3;c.nb_event_ports=workers+1;c.nb_events_limit=info.max_num_events<0?-1:511;c.nb_event_queue_flows=1024;c.nb_event_port_dequeue_depth=1;c.nb_event_port_enqueue_depth=1;
 if(rte_event_dev_configure(0,&c))rte_exit(1,"event configure\n");
 for(unsigned q=0;q<3;q++){struct rte_event_queue_conf qc;if(rte_event_queue_default_conf_get(0,q,&qc))rte_exit(1,"queue defaults\n");qc.schedule_type=RTE_SCHED_TYPE_PARALLEL;qc.event_queue_cfg=0;qc.nb_atomic_flows=1024;qc.nb_atomic_order_sequences=1024;if(rte_event_queue_setup(0,q,&qc))rte_exit(1,"queue setup\n");}
 for(unsigned p=0;p<=workers;p++){struct rte_event_port_conf pc;if(rte_event_port_default_conf_get(0,p,&pc))rte_exit(1,"port defaults\n");pc.dequeue_depth=1;pc.enqueue_depth=1;pc.event_port_cfg=0;if(rte_event_port_setup(0,p,&pc))rte_exit(1,"port setup\n");}
 dispatch_map(d,0);printf("PIPELINE_DISPATCH driver=%s workers=%u ports=%u queues=3 parallel\n",info.driver_name,workers,workers+1);
}
static int dispatch_submit(struct tile_dispatch *d,void *ptr){(void)d;struct rte_event ev={0};ev.event_ptr=ptr;ev.op=RTE_EVENT_OP_NEW;ev.queue_id=0;ev.event_type=RTE_EVENT_TYPE_CPU;ev.sched_type=RTE_SCHED_TYPE_PARALLEL;ev.priority=RTE_EVENT_DEV_PRIORITY_NORMAL;return rte_event_enqueue_burst(0,0,&ev,1)==1?0:-1;}
static int dispatch_take(struct tile_dispatch *d,unsigned port,struct tile_task *t){(void)d;if(!rte_event_dequeue_burst(0,port,&t->ev,1,0))return -1;t->ptr=t->ev.event_ptr;return 0;}
static void dispatch_route(unsigned port,struct tile_task *t,unsigned q){t->ev.op=RTE_EVENT_OP_FORWARD;t->ev.queue_id=q;while(!rte_event_enqueue_burst(0,port,&t->ev,1))rte_pause();}
static inline void dispatch_stage(struct tile_dispatch *d,unsigned port,struct tile_task *t){(void)d;dispatch_route(port,t,1);}
static void dispatch_complete(struct tile_dispatch *d,unsigned port,struct tile_task *t){(void)d;dispatch_route(port,t,2);}
static int dispatch_done(struct tile_dispatch *d,void **ptr){(void)d;struct rte_event ev;if(!rte_event_dequeue_burst(0,0,&ev,1,0))return -1;*ptr=ev.event_ptr;ev.op=RTE_EVENT_OP_RELEASE;while(!rte_event_enqueue_burst(0,0,&ev,1))rte_pause();return 0;}
static void dispatch_close(struct tile_dispatch *d){(void)d;rte_event_dev_stop(0);rte_event_dev_close(0);}
#endif
