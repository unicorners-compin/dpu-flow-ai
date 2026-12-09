#ifndef TILENIC_STAGE2_DISPATCH_H
#define TILENIC_STAGE2_DISPATCH_H
#include <stdatomic.h>
#include <pthread.h>
#include <sched.h>
#ifdef TN_STAGE2_DPDK
static struct tile_dispatch tn2_dispatch;
static inline void tn2_dispatch_init(void){fprintf(stderr,"TN2_INIT eventdev begin\n");dispatch_init(&tn2_dispatch,1,1);fprintf(stderr,"TN2_INIT eventdev ready\n");}
static inline int tn2_dispatch_submit(void *p){if((uintptr_t)p&7u)tn2_fail("unaligned SSO task pointer");atomic_thread_fence(memory_order_release);return dispatch_submit(&tn2_dispatch,p);}
static struct tile_task tn2_taken;
static inline void *tn2_dispatch_take(void){if(dispatch_take(&tn2_dispatch,1,&tn2_taken))return NULL;atomic_thread_fence(memory_order_acquire);return tn2_taken.ptr;}
static inline void tn2_dispatch_complete(void *p){if(p!=tn2_taken.ptr)tn2_fail("event pointer mismatch");atomic_thread_fence(memory_order_release);dispatch_complete(&tn2_dispatch,1,&tn2_taken);}
static inline void *tn2_dispatch_done(void){void *p;if(dispatch_done(&tn2_dispatch,&p))return NULL;atomic_thread_fence(memory_order_acquire);return p;}
static inline void tn2_dispatch_close(void){dispatch_close(&tn2_dispatch);}
#else
/* Single-producer/single-consumer queues. Release/acquire publishes score data. */
static void *tn2_input[2048],*tn2_output[2048];static _Atomic unsigned tn2_ih,tn2_it,tn2_oh,tn2_ot;
static inline void tn2_dispatch_init(void){tn2_ih=tn2_it=tn2_oh=tn2_ot=0;}
static inline int tn2_dispatch_submit(void *p){unsigned h=atomic_load(&tn2_ih),t=atomic_load_explicit(&tn2_it,memory_order_acquire);if(h-t==2048)return -1;tn2_input[h%2048]=p;atomic_store_explicit(&tn2_ih,h+1,memory_order_release);return 0;}
static inline void *tn2_dispatch_take(void){unsigned t=atomic_load(&tn2_it);if(t==atomic_load_explicit(&tn2_ih,memory_order_acquire))return NULL;void *p=tn2_input[t%2048];atomic_store_explicit(&tn2_it,t+1,memory_order_release);return p;}
static inline void tn2_dispatch_complete(void *p){unsigned h=atomic_load(&tn2_oh);while(h-atomic_load_explicit(&tn2_ot,memory_order_acquire)==2048)sched_yield();tn2_output[h%2048]=p;atomic_store_explicit(&tn2_oh,h+1,memory_order_release);}
static inline void *tn2_dispatch_done(void){unsigned t=atomic_load(&tn2_ot);if(t==atomic_load_explicit(&tn2_oh,memory_order_acquire))return NULL;void *p=tn2_output[t%2048];atomic_store_explicit(&tn2_ot,t+1,memory_order_release);return p;}
static inline void tn2_dispatch_close(void){if(tn2_ih!=tn2_it||tn2_oh!=tn2_ot)tn2_fail("undrained CPU dispatch");}
#endif
#endif
