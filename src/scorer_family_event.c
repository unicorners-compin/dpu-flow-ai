#include "scorer_family.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include <time.h>
#include <rte_lcore.h>
#include <rte_launch.h>
#include "pipeline_dispatch.h"
#define NT 4096
#define DEPTH 256
static struct family_model model;static struct tile_dispatch dispatch;static uint8_t *rgb;static float reference[NT];static _Atomic int begin,stop;
struct job {unsigned tile;uint64_t issued,compute,queue;float score;} __attribute__((aligned(128)));
static struct job jobs[DEPTH];static uint64_t errors;static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static int worker(void *arg){unsigned port=(unsigned)(uintptr_t)arg;while(!begin)rte_pause();while(!stop){struct tile_task t;if(dispatch_take(&dispatch,port,&t)){rte_pause();continue;}struct job *j=t.ptr;uint64_t start=ns();j->queue=start-j->issued;j->score=family_score(&model,rgb+(size_t)j->tile*768,j->tile%256);j->compute=ns()-start;if(memcmp(&j->score,reference+j->tile,4))errors++;dispatch_complete(&dispatch,port,&t);}return 0;}
int main(int argc,char **argv){
 setvbuf(stdout,NULL,_IONBF,0);const char *cp=getenv("TILE_CORPUS"),*dir=getenv("FAMILY_DIR");if(!cp||!dir||rte_eal_init(argc,argv)<0||rte_lcore_count()!=2)return 2;
 FILE *f=fopen(cp,"rb");rgb=malloc(NT*768);if(!f||!rgb||fread(rgb,768,NT,f)!=NT||fgetc(f)!=EOF)return 2;fclose(f);dispatch_init(&dispatch,1,1);
 const char *names[]={"fp32","int8","bnn","depthwise_int8"};
 for(unsigned seed=2419;seed<=2421;seed++)for(unsigned k=0;k<4;k++){
  char path[1024];snprintf(path,sizeof(path),"%s/%s-s%u.bin",dir,names[k],seed);if(family_load(&model,path))return 3;
  for(unsigned i=0;i<NT;i++)reference[i]=family_score(&model,rgb+(size_t)i*768,i%256);
  snprintf(path,sizeof(path),"%s/%s-s%u-dpu-scores.bin",dir,names[k],seed);f=fopen(path,"wb");if(!f||fwrite(reference,4,NT,f)!=NT)return 3;fclose(f);
  for(unsigned rep=0;rep<3;rep++){
   begin=stop=0;errors=0;unsigned core=0;RTE_LCORE_FOREACH_WORKER(core)if(rte_eal_remote_launch(worker,(void*)(uintptr_t)1,core))return 4;
   struct job *available[DEPTH];for(unsigned i=0;i<DEPTH;i++)available[i]=jobs+i;unsigned free_n=DEPTH;uint64_t sent=0,done=0,compute=0,queue=0,residence=0,start=ns();begin=1;
   for(;;){while(free_n&&ns()-start<UINT64_C(5000000000)){struct job *j=available[free_n-1];j->tile=sent%NT;j->issued=ns();if(dispatch_submit(&dispatch,j))break;free_n--;sent++;}
    struct job *j;for(unsigned i=0;i<64&&!dispatch_done(&dispatch,(void**)&j);i++){if(j<jobs||j>=jobs+DEPTH||free_n>=DEPTH)return 5;compute+=j->compute;queue+=j->queue;residence+=ns()-j->issued;available[free_n++]=j;done++;}
    if(ns()-start>=UINT64_C(5000000000)&&sent==done)break;if(ns()-start>UINT64_C(20000000000))return 6;
   }
   stop=1;rte_eal_mp_wait_lcore();uint64_t elapsed=ns()-start;
   printf("{\"model\":\"%s-s%u\",\"rep\":%u,\"workers\":1,\"tiles\":%lu,\"seconds\":%.9f,\"rgb_bps\":%.3f,\"compute_us\":%.6f,\"queue_us\":%.6f,\"residence_us\":%.6f,\"errors\":%lu}\n",names[k],seed,rep,done,elapsed/1e9,done*768.*8/(elapsed/1e9),compute/(double)done/1000,queue/(double)done/1000,residence/(double)done/1000,errors);
   if(errors)return 7;
  }family_free(&model);
 }
 dispatch_close(&dispatch);rte_eal_cleanup();free(rgb);return 0;
}
