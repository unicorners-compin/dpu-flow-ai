/* Native model / bounded pipeline screen. No NIC or eventdev claims. */
#define _GNU_SOURCE
#include "decoder_screen.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct record {uint32_t mode;uint8_t data[768];};
_Static_assert(sizeof(struct record)==772,"record layout");
struct slot { _Alignas(128) _Atomic unsigned state;const struct record *record;uint64_t stamp;float h[1024];uint8_t rgb[768];};
struct stat { _Alignas(128) uint64_t first,second,count;};
static struct ds_model model;
static struct slot slots[64];
static struct stat stats[16];
static struct record *input;
static _Atomic uint64_t admitted,next_first,next_last;
static uint64_t total;
static unsigned records,workers,first_workers,first_cpu;
static int pipeline;
static pthread_barrier_t barrier;
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void pause_core(void){
#ifdef __aarch64__
    __asm__ volatile("yield");
#else
    __asm__ volatile("pause");
#endif
}
static void *worker(void *arg){
    unsigned id=(unsigned)(uintptr_t)arg;cpu_set_t set;CPU_ZERO(&set);CPU_SET(first_cpu+id,&set);
    if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set))exit(7);
    pthread_barrier_wait(&barrier);
    int second=pipeline&&id>=first_workers;
    for(;;){
        uint64_t i=atomic_fetch_add_explicit(second?&next_last:&next_first,1,memory_order_relaxed);
        if(i>=total)break;
        while(i>=atomic_load_explicit(&admitted,memory_order_acquire))pause_core();
        struct slot *j=&slots[i%64];
        if(second)while(atomic_load_explicit(&j->state,memory_order_acquire)!=2)pause_core();
        uint64_t t=now(),mid=t;unsigned mode=j->record->mode;
        if(!second){ds_first(&model,j->record->data,mode,j->h);mid=now();stats[id].first+=mid-t;}
        if(!pipeline||second){ds_last(&model,j->record->data,mode,j->h,j->rgb);stats[id].second+=now()-mid;}
        stats[id].count++;
        atomic_store_explicit(&j->state,pipeline&&!second?2:3,memory_order_release);
    }
    return NULL;
}
static int compare(const void *a,const void *b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
int main(int argc,char **argv){
    if(argc!=9||ds_load(&model,argv[1]))return 2;
    workers=(unsigned)atoi(argv[5]);first_workers=(unsigned)atoi(argv[6]);first_cpu=(unsigned)atoi(argv[8]);
    unsigned repeats=(unsigned)atoi(argv[7]);pipeline=!strcmp(argv[4],"pipeline");
    if((strcmp(argv[4],"replica")&&!pipeline)||!workers||workers>16||!repeats||repeats>10000||first_cpu+workers>CPU_SETSIZE||(pipeline&&(!first_workers||first_workers>=workers)))return 2;
    FILE *f=fopen(argv[2],"rb");if(!f||fseek(f,0,SEEK_END))return 3;long bytes=ftell(f);rewind(f);
    if(bytes<=0||bytes%772||bytes>400000000L)return 3;
    records=(unsigned)(bytes/772);input=malloc((size_t)bytes);uint8_t *output=malloc((size_t)records*768);
    if(!input||!output||fread(input,1,(size_t)bytes,f)!=(size_t)bytes)return 3;fclose(f);
    for(unsigned i=0;i<records;i++)if(input[i].mode>2)return 3;
    total=(uint64_t)records*repeats;if(total>50000000)return 3;
    double *lat=malloc((size_t)(total/97+1)*sizeof(double));if(!lat)return 3;
    cpu_set_t set;CPU_ZERO(&set);CPU_SET(first_cpu?first_cpu-1:first_cpu,&set);
    if(sched_setaffinity(0,sizeof(set),&set))return 7;
    pthread_t threads[16];if(pthread_barrier_init(&barrier,NULL,workers+1))return 4;
    for(unsigned i=0;i<workers;i++)if(pthread_create(threads+i,NULL,worker,(void*)(uintptr_t)i))return 4;
    pthread_barrier_wait(&barrier);uint64_t start=now(),sent=0,done=0,nlat=0;int equal=1;
    while(done<total){
        while(sent<total&&sent-done<64){
            struct slot *j=&slots[sent%64];j->record=input+sent%records;j->stamp=now();
            atomic_store_explicit(&j->state,1,memory_order_relaxed);sent++;
            atomic_store_explicit(&admitted,sent,memory_order_release);
        }
        struct slot *j=&slots[done%64];
        if(atomic_load_explicit(&j->state,memory_order_acquire)!=3){pause_core();continue;}
        uint64_t end=now();if(done%97==0)lat[nlat++]=(end-j->stamp)/1000.;
        uint8_t *dest=output+(done%records)*768;
        if(done<records)memcpy(dest,j->rgb,768);else if(memcmp(dest,j->rgb,768))equal=0;
        done++;
    }
    uint64_t elapsed=now()-start;
    for(unsigned i=0;i<workers;i++)pthread_join(threads[i],NULL);
    qsort(lat,(size_t)nlat,sizeof(double),compare);uint64_t first=0,last=0;
    for(unsigned i=0;i<workers;i++){first+=stats[i].first;last+=stats[i].second;}
    if(strcmp(argv[3],"-")){f=fopen(argv[3],"wb");if(!f||fwrite(output,768,records,f)!=records||fclose(f))return 3;}
    printf("{\"scope\":\"native CPU bounded-window model scheduling, no NIC/eventdev\",\"mapping\":\"%s\",\"workers\":%u,\"first_workers\":%u,\"coordinator_cpu\":%u,\"first_worker_cpu\":%u,\"window\":64,\"tiles\":%lu,\"repeats\":%u,\"elapsed_s\":%.9f,\"tiles_s\":%.6f,\"first_us\":%.6f,\"second_us\":%.6f,\"latency_sample_stride\":97,\"latency_p50_us\":%.6f,\"latency_p99_us\":%.6f,\"repeated_pixels_equal\":%s}\n",argv[4],workers,first_workers,first_cpu?first_cpu-1:first_cpu,first_cpu,total,repeats,elapsed/1e9,total*1e9/elapsed,first/1000./total,last/1000./total,lat[nlat/2],lat[(nlat-1)*99/100],equal?"true":"false");
    free(lat);free(input);free(output);pthread_barrier_destroy(&barrier);return equal?0:5;
}
