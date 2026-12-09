#ifndef TILENIC_WIRE_SERVICE_H
#define TILENIC_WIRE_SERVICE_H
#include <stdint.h>
#include <limits.h>
/* This is an emulated bottleneck service clock, not the hardware NIC rate.
 * No credit accrues while waiting for an eligible packet. */
struct tn_wire_service { uint64_t link_free_ns,commit_ns,emit_deadline_ns;unsigned pending; };
static inline int tn_serial_ns(unsigned bytes,uint64_t rate,uint64_t *ns){
 if(!bytes||bytes>65536||!rate)return -1;
 uint64_t bits_ns=(uint64_t)bytes*UINT64_C(8000000000);
 *ns=bits_ns/rate+(bits_ns%rate!=0);return 0;
}
static inline void tn_wire_init(struct tn_wire_service *w,uint64_t initial_ns){
 w->link_free_ns=initial_ns;w->commit_ns=0;w->emit_deadline_ns=0;w->pending=0;
}
static inline int tn_wire_commit(struct tn_wire_service *w,uint64_t now_ns,unsigned bytes,uint64_t rate){
 uint64_t duration;
 if(w->pending||now_ns<w->link_free_ns||tn_serial_ns(bytes,rate,&duration)||now_ns>UINT64_MAX-duration)return -1;
 w->pending=1;w->commit_ns=now_ns;w->emit_deadline_ns=now_ns+duration;return 0;
}
static inline int tn_wire_finish(struct tn_wire_service *w,uint64_t emitted_ns){
 if(!w->pending||emitted_ns<w->emit_deadline_ns)return -1;
 w->link_free_ns=emitted_ns;w->pending=0;return 0;
}
#endif
