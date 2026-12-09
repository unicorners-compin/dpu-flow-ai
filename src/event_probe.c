#include <stdio.h>
#include <rte_eal.h>
#include <rte_eventdev.h>
int main(int argc,char **argv) {
    if(rte_eal_init(argc,argv)<0)return 2;
    unsigned count=rte_event_dev_count();printf("EVENTDEV_COUNT=%u\n",count);
    for(unsigned i=0;i<count;i++) {
        struct rte_event_dev_info info={0};
        if(rte_event_dev_info_get((uint8_t)i,&info))return 3;
        printf("EVENTDEV id=%u driver=%s queues=%u ports=%u flows=%u caps=0x%x\n",
               i,info.driver_name,info.max_event_queues,info.max_event_ports,
               info.max_event_queue_flows,info.event_dev_cap);
    }
    /* Capability probe only: do not configure queues, acquire workers or start. */
    int rc=rte_eal_cleanup();return count && !rc?0:4;
}
