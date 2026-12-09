/* CPU-injected whole-block inference: hardware SSO versus software rings.
 * This is an in-process compute/scheduler test, not network throughput. */
#include "tile_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include <time.h>
#include <rte_malloc.h>
#include <rte_lcore.h>
#include <rte_launch.h>
#include "tile_dispatch.h"

struct bench_job { unsigned id,worker; uint64_t start,compute; };
static struct tile_dispatch dispatch;
static struct tile_model model;
static uint8_t *input,*output;
static unsigned input_bytes,output_bytes,blocks,total;
static int decode;
static _Atomic int stopping;
static uint64_t ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (uint64_t)t.tv_sec*1000000000+t.tv_nsec; }
static void calculate(unsigned id,uint8_t *out) {
    const uint8_t *in=input+(id%blocks)*input_bytes;
    if(decode)tile_decode(&model,(const int8_t*)in,out);
    else tile_encode(&model,in,(int8_t*)out);
}
static int run_worker(void *arg) {
    unsigned port=(unsigned)(uintptr_t)arg;
    while(!atomic_load_explicit(&stopping,memory_order_relaxed)) {
        struct tile_task t;
        if(dispatch_take(&dispatch,port,&t)){rte_pause();continue;}
        struct bench_job *j=t.ptr; uint64_t start=ns();
        calculate(j->id,output+(size_t)j->id*output_bytes);
        j->compute=ns()-start; j->worker=port;
        dispatch_complete(&dispatch,port,&t);
    }
    return 0;
}
static int compare_u64(const void *a,const void *b) {
    uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b; return (x>y)-(x<y);
}
int main(int argc,char **argv) {
    const char *path=getenv("TILE_MODEL"),*corpus=getenv("TILE_CORPUS");
    const char *mode=getenv("TILE_DISPATCH"),*op=getenv("TILE_OPERATION");
    if(!path || !corpus || !mode || !op ||
       (strcmp(mode,"ring") && strcmp(mode,"event")) ||
       (strcmp(op,"encode") && strcmp(op,"decode")))return 2;
    if(tile_model_load(&model,path))return 3;
    model.spatial_kernel=3;decode=!strcmp(op,"decode");
    input_bytes=decode?LATENT_BYTES:BLOCK_BYTES;
    output_bytes=decode?BLOCK_BYTES:LATENT_BYTES;
    FILE *f=fopen(corpus,"rb");if(!f)return 4;
    if(fseek(f,0,SEEK_END))return 4;
    long bytes=ftell(f);rewind(f);
    if(bytes<=0 || bytes%input_bytes || bytes>(long)input_bytes*4096)return 4;
    blocks=(unsigned)(bytes/input_bytes);total=4096;
    input=malloc(bytes);output=calloc(total,output_bytes);
    uint8_t *reference=malloc((size_t)blocks*output_bytes);
    uint64_t *latency=calloc(total,sizeof(*latency));
    unsigned char *seen=calloc(total,1);
    if(!input || !output || !reference || !latency || !seen || fread(input,1,bytes,f)!=(size_t)bytes)return 4;
    fclose(f);
    for(unsigned i=0;i<blocks;i++)calculate(i,reference+(size_t)i*output_bytes);
    if(rte_eal_init(argc,argv)<0)return 5;
    unsigned workers=rte_lcore_count()-1;
    if(!workers || workers>16)return 5;
    dispatch_init(&dispatch,workers,!strcmp(mode,"event"));
    struct bench_job *jobs=rte_zmalloc("bench_jobs",256*sizeof(*jobs),128);
    if(!jobs)return 5;
    unsigned core,port=0;
    RTE_LCORE_FOREACH_WORKER(core)
        if(rte_eal_remote_launch(run_worker,(void*)(uintptr_t)++port,core))return 5;
    unsigned sent=0,done=0,flight=0,counts[17]={0},peak=0;
    uint64_t computes[17]={0},start=ns();
    /* Slot identities follow completion, not arrival order. */
    struct bench_job *free_jobs[256];unsigned free_count=256;
    for(unsigned i=0;i<256;i++)free_jobs[i]=jobs+i;
    while(done<total) {
        if(ns()-start>UINT64_C(60000000000))rte_exit(6,"benchmark deadline exceeded\n");
        if(sent<total && free_count) {
            struct bench_job *j=free_jobs[free_count-1];j->id=sent;j->start=ns();
            if(!dispatch_submit(&dispatch,j)) {free_count--;sent++;flight++;if(flight>peak)peak=flight;}
        }
        struct bench_job *j;
        if(!dispatch_done(&dispatch,(void**)&j)) {
            if(j<jobs || j>=jobs+256 || j->id>=total || seen[j->id] || !j->worker || j->worker>workers)
                rte_exit(6,"invalid/duplicate completion\n");
            seen[j->id]=1;latency[j->id]=ns()-j->start;
            counts[j->worker]++;computes[j->worker]+=j->compute;
            free_jobs[free_count++]=j;flight--;done++;
        }
    }
    uint64_t elapsed=ns()-start;
    atomic_store(&stopping,1);rte_eal_mp_wait_lcore();
    unsigned mismatch=0,active=0;
    for(unsigned i=0;i<total;i++)
        if(memcmp(output+(size_t)i*output_bytes,reference+(size_t)(i%blocks)*output_bytes,output_bytes))mismatch++;
    for(unsigned p=1;p<=workers;p++)if(counts[p])active++;
    qsort(latency,total,sizeof(*latency),compare_u64);
    printf("RESULT {\"backend\":\"%s\",\"operation\":\"%s\",\"workers\":%u,\"active_workers\":%u,\"blocks\":%u,\"model_id\":%u,\"elapsed_ns\":%lu,\"blocks_per_second\":%.3f,\"p99_residence_ns\":%lu,\"peak\":%u,\"mismatched_blocks\":%u,\"worker_counts\":[",
           mode,op,workers,active,total,model.id,elapsed,total*1e9/elapsed,latency[(total-1)*99/100],peak,mismatch);
    for(unsigned p=1;p<=workers;p++)printf("%s%u",p==1?"":",",counts[p]);
    printf("],\"worker_compute_ns\":[");
    for(unsigned p=1;p<=workers;p++)printf("%s%lu",p==1?"":",",computes[p]);
    printf("]}\n");
    dispatch_close(&dispatch);rte_free(jobs);rte_eal_cleanup();
    free(input);free(output);free(reference);free(latency);free(seen);
    return mismatch || active!=workers?7:0;
}
