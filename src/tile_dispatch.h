#ifndef TILE_DISPATCH_H
#define TILE_DISPATCH_H
/* One producer/completion core, independent whole-block workers. Each core
 * owns a distinct Event port. Both work and completion travel through SSO. */
#include <rte_eventdev.h>
#include <rte_ring.h>
#include <rte_pause.h>
#include <rte_eal.h>
#include <string.h>

struct tile_dispatch {
    unsigned workers;
    int event;
    struct rte_ring *work, *completed;
};
struct tile_task { void *ptr; struct rte_event ev; };
static void dispatch_init(struct tile_dispatch *d, unsigned workers, int event) {
    d->workers=workers; d->event=event;
    if(!event) {
        d->work=rte_ring_create("tile_work",512,rte_socket_id(),RING_F_SP_ENQ);
        d->completed=rte_ring_create("tile_done",512,rte_socket_id(),RING_F_SC_DEQ);
        if(!d->work || !d->completed)rte_exit(1,"dispatch rings failed\n");
        return;
    }
    struct rte_event_dev_info info={0};
    if(rte_event_dev_count()!=1 || rte_event_dev_info_get(0,&info) ||
       strcmp(info.driver_name,"event_octeontx2") || info.max_event_ports<workers+1)
        rte_exit(1,"Expected OCTEON TX2 SSO with %u ports\n",workers+1);
    struct rte_event_dev_config c={0};
    c.nb_event_queues=2; c.nb_event_ports=workers+1;
    c.nb_events_limit=info.max_num_events<0?-1:511;
    c.nb_event_queue_flows=1024;
    c.nb_event_port_dequeue_depth=1; c.nb_event_port_enqueue_depth=1;
    if(rte_event_dev_configure(0,&c))rte_exit(1,"event configure failed\n");
    for(unsigned q=0;q<2;q++) {
        struct rte_event_queue_conf qc;
        if(rte_event_queue_default_conf_get(0,q,&qc))rte_exit(1,"queue defaults failed\n");
        qc.schedule_type=RTE_SCHED_TYPE_PARALLEL; qc.event_queue_cfg=0;
        qc.nb_atomic_flows=1024; qc.nb_atomic_order_sequences=1024;
        if(rte_event_queue_setup(0,q,&qc))rte_exit(1,"queue setup failed\n");
    }
    for(unsigned p=0;p<=workers;p++) {
        struct rte_event_port_conf pc;
        if(rte_event_port_default_conf_get(0,p,&pc))rte_exit(1,"port defaults failed\n");
        pc.dequeue_depth=1; pc.enqueue_depth=1; pc.event_port_cfg=0;
        uint8_t q=p?0:1;
        if(rte_event_port_setup(0,p,&pc) || rte_event_port_link(0,p,&q,NULL,1)!=1)
            rte_exit(1,"port setup/link failed\n");
    }
    if(rte_event_dev_start(0))rte_exit(1,"event start failed\n");
    printf("DISPATCH driver=%s workers=%u ports=%u queues=2 schedule=parallel\n",
           info.driver_name,workers,workers+1);
}
static int dispatch_submit(struct tile_dispatch *d, void *ptr) {
    if(!d->event)return rte_ring_enqueue(d->work,ptr);
    struct rte_event ev={0};
    ev.event_ptr=ptr; ev.op=RTE_EVENT_OP_NEW; ev.queue_id=0;
    ev.event_type=RTE_EVENT_TYPE_CPU; ev.sched_type=RTE_SCHED_TYPE_PARALLEL;
    ev.priority=RTE_EVENT_DEV_PRIORITY_NORMAL;
    return rte_event_enqueue_burst(0,0,&ev,1)==1?0:-1;
}
static int dispatch_take(struct tile_dispatch *d, unsigned port, struct tile_task *t) {
    if(!d->event)return rte_ring_dequeue(d->work,&t->ptr);
    if(!rte_event_dequeue_burst(0,port,&t->ev,1,0))return -1;
    t->ptr=t->ev.event_ptr; return 0;
}
static void dispatch_complete(struct tile_dispatch *d, unsigned port, struct tile_task *t) {
    if(!d->event) { while(rte_ring_enqueue(d->completed,t->ptr))rte_pause(); return; }
    t->ev.op=RTE_EVENT_OP_FORWARD; t->ev.queue_id=1;
    while(!rte_event_enqueue_burst(0,port,&t->ev,1))rte_pause();
}
static int dispatch_done(struct tile_dispatch *d, void **ptr) {
    if(!d->event)return rte_ring_dequeue(d->completed,ptr);
    struct rte_event ev;
    if(!rte_event_dequeue_burst(0,0,&ev,1,0))return -1;
    *ptr=ev.event_ptr; ev.op=RTE_EVENT_OP_RELEASE;
    while(!rte_event_enqueue_burst(0,0,&ev,1))rte_pause();
    return 0;
}
/* Call only after all submitted work has completed and workers have joined. */
static void dispatch_close(struct tile_dispatch *d) {
    if(d->event) { rte_event_dev_stop(0); rte_event_dev_close(0); }
    else { rte_ring_free(d->work); rte_ring_free(d->completed); }
}
#endif
