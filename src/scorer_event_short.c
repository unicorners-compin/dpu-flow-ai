/* Bounded representation screen: hardware eventdev, replicated whole tile. */
#include "scorer_compact.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include <math.h>
#include <time.h>
#include <rte_lcore.h>
#include <rte_launch.h>
#include "tile_dispatch.h"
#define NW 16
#define DEPTH 256
#define NT 4096
#define BINS 20001
struct job {unsigned tile; uint64_t issued,busy,wait;};
struct stat {uint64_t done,busy,empty,errors;double checksum;char pad[64];} __attribute__((aligned(128)));
static struct stat stats[NW+1];
static struct job jobs[DEPTH];
static struct tile_dispatch dispatch;
static struct sv1_model model;
static uint8_t *rgb;
static float reference[NT][2];
static unsigned variant;
static _Atomic int begin,stop;
static const char *names[]={"legacy_fp32","direct_fp32_control","direct_int8","direct_packed_bits"};
static const unsigned sizes[]={4096,4096,1024,128};
static uint64_t hist[3][BINS];
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void calc(unsigned i,unsigned kind,float *g){
    uint8_t base[3];const uint8_t *x=rgb+(size_t)i*768;
    if(kind<2){float h[1024];if(kind==0)sv1_analyze(&model,x,base,h);else scorer_direct_f32(&model,x,base,h);sv1_local_score(&model,h,base,i%256,g);}
    else if(kind==2){int8_t h[1024];scorer_direct_i8(&model,x,base,h);scorer_head_i8(&model,h,base,i%256,g);}
    else {uint64_t h[16];scorer_direct_bits(&model,x,base,h);scorer_head_bits(&model,h,base,i%256,g);}
}
static int worker(void *arg){
    unsigned p=(unsigned)(uintptr_t)arg;struct stat *s=stats+p;
    while(!begin)rte_pause();
    while(!stop){
        struct tile_task task;
        if(dispatch_take(&dispatch,p,&task)){s->empty++;rte_pause();continue;}
        struct job *j=task.ptr;float g[2];
        uint64_t start=ns();calc(j->tile,variant,g);uint64_t busy=ns()-start;
        if(!isfinite(g[0])||!isfinite(g[1])||memcmp(g,reference[j->tile],sizeof(g)))s->errors++;
        s->busy+=busy;s->checksum+=g[0];s->done++;
        j->busy=busy;j->wait=start-j->issued;dispatch_complete(&dispatch,p,&task);
    }
    return 0;
}
static void observe(unsigned h,uint64_t value){unsigned bin=value/1000;if(bin>=BINS)bin=BINS-1;hist[h][bin]++;}
/* Exact 1 us bucket upper endpoint; null when the quantile is in overflow. */
static void quantile(unsigned h,uint64_t count,unsigned percent){
    uint64_t target=(count*percent+99)/100,total=0;
    for(unsigned i=0;i<BINS;i++){total+=hist[h][i];if(total>=target){if(i==BINS-1)printf("null");else printf("%u",i+1);return;}}
    printf("null");
}
static void trial(unsigned kind,unsigned rep){
    variant=kind;memset(stats,0,sizeof(stats));memset(hist,0,sizeof(hist));begin=stop=0;
    unsigned core,p=0;RTE_LCORE_FOREACH_WORKER(core)if(rte_eal_remote_launch(worker,(void*)(uintptr_t)++p,core))rte_exit(1,"worker launch\n");
    struct job *free_jobs[DEPTH];for(unsigned i=0;i<DEPTH;i++)free_jobs[i]=jobs+i;unsigned free_n=DEPTH;
    uint64_t sent=0,done=0,wait=0,sojourn=0,retries=0,start=ns(),deadline=start+5000000000ULL;begin=1;
    for(;;){
        while(free_n && ns()<deadline){
            struct job *j=free_jobs[free_n-1];j->tile=sent%NT;j->issued=ns();
            if(dispatch_submit(&dispatch,j)){retries++;break;}free_n--;sent++;
        }
        struct job *j;
        for(unsigned k=0;k<64&&!dispatch_done(&dispatch,(void**)&j);k++){
            if(j<jobs||j>=jobs+DEPTH||free_n>=DEPTH)rte_exit(2,"bad job\n");
            uint64_t residence=ns()-j->issued;
            observe(0,j->busy);observe(1,j->wait);observe(2,residence);
            wait+=j->wait;sojourn+=residence;done++;free_jobs[free_n++]=j;
        }
        uint64_t now=ns();if(now>=deadline&&sent==done)break;
        if(now-start>15000000000ULL)rte_exit(2,"drain deadline\n");
    }
    stop=1;rte_eal_mp_wait_lcore();uint64_t end=ns(),total=0,busy=0,errors=0;
    for(unsigned i=1;i<=NW;i++){total+=stats[i].done;busy+=stats[i].busy;errors+=stats[i].errors;}
    printf("{\"type\":\"result\",\"variant\":\"%s\",\"rep\":%u,\"activation_bytes\":%u,\"seconds\":%.9f,\"offered_seconds\":5,\"tiles\":%lu,\"submitted\":%lu,\"completed\":%lu,\"input_bps\":%.3f,\"compute_mean_us\":%.6f,\"wait_mean_us\":%.6f,\"residence_mean_us\":%.6f,\"model_busy_fraction\":%.9f,\"enqueue_retries\":%lu,\"errors\":%lu,",names[kind],rep,sizes[kind],(end-start)/1e9,total,sent,done,total*768.*8/((end-start)/1e9),busy/(double)total/1000,wait/(double)total/1000,sojourn/(double)total/1000,(double)busy/NW/(end-start),retries,errors);
    const char *metrics[]={"compute","wait","residence"};
    for(unsigned h=0;h<3;h++){printf("\"%s_p50_us_upper\":",metrics[h]);quantile(h,done,50);printf(",\"%s_p95_us_upper\":",metrics[h]);quantile(h,done,95);printf(",\"%s_p99_us_upper\":",metrics[h]);quantile(h,done,99);printf(",\"%s_overflow\":%lu,",metrics[h],hist[h][BINS-1]);}
    printf("\"workers\":[");
    for(unsigned i=1;i<=NW;i++)printf("%s{\"worker\":%u,\"tiles\":%lu,\"compute_ns\":%lu,\"empty_polls\":%lu,\"checksum\":%.12g}",i>1?",":"",i,stats[i].done,stats[i].busy,stats[i].empty,stats[i].checksum);puts("]}");
    if(total!=done||done!=sent||errors)rte_exit(2,"completion/score mismatch\n");
}
int main(int argc,char **argv){
    const char *mp=getenv("TILE_MODEL"),*cp=getenv("TILE_CORPUS");if(!mp||!cp||sv1_load(&model,mp))return 2;
    FILE *f=fopen(cp,"rb");if(!f)return 2;fseek(f,0,SEEK_END);long bytes=ftell(f);rewind(f);if(bytes!=NT*768)return 2;
    rgb=malloc(bytes);if(!rgb||fread(rgb,1,bytes,f)!=(size_t)bytes)return 2;fclose(f);
    for(unsigned i=0;i<NT;i++){calc(i,0,reference[i]);for(unsigned k=1;k<4;k++){float g[2];calc(i,k,g);if(memcmp(g,reference[i],sizeof(g)))return 3;}}
    if(rte_eal_init(argc,argv)<0||rte_lcore_count()!=NW+1)return 2;
    setvbuf(stdout,NULL,_IONBF,0);dispatch_init(&dispatch,NW,1);
    printf("{\"type\":\"config\",\"tiles\":4096,\"workers\":16,\"coordinators\":1,\"depth\":256,\"eventdev\":true,\"seconds_per_trial\":5,\"trials\":12,\"model_id\":\"%016lx\",\"reference\":\"both outputs bitwise checked for every completion\",\"histogram_resolution_us\":1,\"histogram_overflow_us\":20000}\n",model.id);
    for(unsigned r=0;r<3;r++)for(unsigned pos=0;pos<4;pos++)trial((pos+r)%4,r);
    dispatch_close(&dispatch);rte_eal_cleanup();sv1_free(&model);free(rgb);return 0;
}
