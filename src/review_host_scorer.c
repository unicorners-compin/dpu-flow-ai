#include "sv1_model.h"
#include "scorer_compact.h"
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
static struct sv1_model m;
static pthread_t threads[8];
static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t go=PTHREAD_COND_INITIALIZER,done=PTHREAD_COND_INITIALIZER;
static unsigned generation,finished,begin,end,nworkers;
static int quit,affinity_error;
static const uint8_t *input;
static float *output;
static uint64_t cpu_ns;
static int cpus[8];
static uint64_t cpu(void){struct timespec t;clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void *worker(void *arg){unsigned id=(unsigned)(uintptr_t)arg;cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpus[id],&mask);int rc=pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask);unsigned seen=0;
 pthread_mutex_lock(&mu);affinity_error|=rc;
 for(;;){while(!quit&&seen==generation)pthread_cond_wait(&go,&mu);if(quit)break;seen=generation;unsigned b=begin,e=end;const uint8_t *x=input;float *y=output;pthread_mutex_unlock(&mu);
  uint64_t t=cpu();for(unsigned i=b+id;i<e;i+=nworkers){uint8_t base[3];uint64_t signs[16];float g[2];scorer_direct_bits(&m,x+i*768,base,signs);scorer_head_bits(&m,signs,base,i,g);y[i]=g[0];}uint64_t dt=cpu()-t;
  pthread_mutex_lock(&mu);cpu_ns+=dt;if(++finished==nworkers)pthread_cond_signal(&done);
 }pthread_mutex_unlock(&mu);return NULL;}
int review_init(const char *path,const int *cores,unsigned n){if(n!=8||nworkers)return -1;if(sv1_load(&m,path))return -2;nworkers=n;memcpy(cpus,cores,n*sizeof(int));for(unsigned i=0;i<n;i++)if(pthread_create(&threads[i],NULL,worker,(void*)(uintptr_t)i))abort();return 0;}
int review_score(const uint8_t *x,unsigned b,unsigned e,float *y,uint64_t *cost){if(b>=e||e>256)return -1;pthread_mutex_lock(&mu);input=x;output=y;begin=b;end=e;finished=0;cpu_ns=0;generation++;pthread_cond_broadcast(&go);while(finished<nworkers)pthread_cond_wait(&done,&mu);*cost=cpu_ns;int rc=affinity_error;pthread_mutex_unlock(&mu);return rc;}
void review_close(void){pthread_mutex_lock(&mu);quit=1;pthread_cond_broadcast(&go);pthread_mutex_unlock(&mu);for(unsigned i=0;i<nworkers;i++)pthread_join(threads[i],NULL);sv1_free(&m);}
