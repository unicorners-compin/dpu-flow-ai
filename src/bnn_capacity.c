/* Saturated execution of the exact deployed analysis + local score, on DPU. */
#include "sv1_model.h"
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
#define NJ 480
struct job {unsigned tile,worker;uint64_t issued,busy,wait;float score;};
struct stat { _Atomic uint64_t done;uint64_t busy,empty,errors;double checksum;char pad[64];} __attribute__((aligned(128)));
static struct stat stats[NW+1];static struct job jobs[NJ];static struct tile_dispatch dispatch;static struct sv1_model model;
static uint8_t *rgb;static float *reference;static unsigned tiles,direct;
static _Atomic int begin,stop;static uint64_t deadline;
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static float calc(unsigned i){float h[1024],g[2];uint8_t base[3];sv1_analyze(&model,rgb+(size_t)i*768,base,h);sv1_local_score(&model,h,base,i%256,g);return g[0];}
static int worker(void *arg){unsigned p=(unsigned)(uintptr_t)arg,i=p-1;struct stat *s=stats+p;while(!begin)rte_pause();
 while(!stop){
  struct tile_task task;struct job *j=NULL;
  if(!direct){if(dispatch_take(&dispatch,p,&task)){s->empty++;rte_pause();continue;}j=task.ptr;i=j->tile;}
  uint64_t start=ns();float score=calc(i);uint64_t busy=ns()-start;
  if(!isfinite(score)||memcmp(&score,reference+i,4))s->errors++;
  s->busy+=busy;s->checksum+=score;atomic_fetch_add_explicit(&s->done,1,memory_order_relaxed);
  if(j){j->worker=p;j->busy=busy;j->wait=start-j->issued;j->score=score;dispatch_complete(&dispatch,p,&task);}
  else{i=(i+NW)%tiles;if(ns()>=deadline)break;}
 }return 0;
}
static void trial(const char *kind,unsigned depth,unsigned seconds,unsigned rep){
 direct=!strcmp(kind,"direct");memset(stats,0,sizeof(stats));begin=stop=0;
 unsigned core,p=0;RTE_LCORE_FOREACH_WORKER(core)if(rte_eal_remote_launch(worker,(void*)(uintptr_t)++p,core))rte_exit(1,"worker launch\n");
 struct job *free_jobs[NJ];for(unsigned i=0;i<depth;i++)free_jobs[i]=jobs+i;unsigned free_n=depth;
 uint64_t sent=0,done=0,wait=0,retries=0,start=ns(),previous=start,last_done=0;deadline=start+(uint64_t)seconds*1000000000;begin=1;
 for(;;){
  uint64_t now=ns();
  if(!direct){
   while(free_n&&now<deadline){struct job *j=free_jobs[free_n-1];j->tile=sent%tiles;j->issued=ns();if(dispatch_submit(&dispatch,j)){retries++;break;}free_n--;sent++;}
   struct job *j;for(unsigned k=0;k<64&&!dispatch_done(&dispatch,(void**)&j);k++){if(j<jobs||j>=jobs+depth||free_n>=depth)rte_exit(2,"bad job\n");wait+=j->wait;done++;free_jobs[free_n++]=j;}
  }else{done=0;for(unsigned i=1;i<=NW;i++)done+=atomic_load_explicit(&stats[i].done,memory_order_relaxed);}
  if(now-previous>=1000000000){printf("{\"type\":\"sample\",\"kind\":\"%s\",\"depth\":%u,\"rep\":%u,\"elapsed_s\":%.9f,\"completed\":%lu,\"interval_bps\":%.3f}\n",kind,depth,rep,(now-start)/1e9,done,(done-last_done)*768.*8/((now-previous)/1e9));previous=now;last_done=done;}
  if(now>=deadline&&(direct||sent==done))break;
  if(now-start>(uint64_t)(seconds+10)*1000000000)rte_exit(2,"drain deadline\n");
 }
 stop=1;rte_eal_mp_wait_lcore();uint64_t end=ns(),total=0,busy=0,errors=0;for(unsigned i=1;i<=NW;i++){total+=stats[i].done;busy+=stats[i].busy;errors+=stats[i].errors;}
 if((!direct&&(total!=done||done!=sent))||errors)rte_exit(2,"completion/score mismatch\n");
 printf("{\"type\":\"result\",\"kind\":\"%s\",\"depth\":%u,\"rep\":%u,\"seconds\":%.9f,\"tiles\":%lu,\"input_bps\":%.3f,\"model_busy_fraction\":%.9f,\"queue_wait_ns\":%lu,\"enqueue_retries\":%lu,\"errors\":%lu,\"workers\":[",kind,depth,rep,(end-start)/1e9,total,total*768.*8/((end-start)/1e9),(double)busy/NW/(end-start),wait,retries,errors);
 for(unsigned i=1;i<=NW;i++)printf("%s{\"worker\":%u,\"tiles\":%lu,\"compute_ns\":%lu,\"empty_polls\":%lu,\"checksum\":%.12g}",i>1?",":"",i,(uint64_t)stats[i].done,stats[i].busy,stats[i].empty,stats[i].checksum);puts("]}");
}
int main(int argc,char **argv){
 const char *mp=getenv("TILE_MODEL"),*cp=getenv("TILE_CORPUS");if(!mp||!cp||sv1_load(&model,mp))return 2;
 FILE *f=fopen(cp,"rb");if(!f)return 2;fseek(f,0,SEEK_END);long bytes=ftell(f);rewind(f);if(bytes!=64*256*768)return 2;tiles=bytes/768;rgb=malloc(bytes);reference=malloc(tiles*4);if(!rgb||!reference||fread(rgb,1,bytes,f)!=(size_t)bytes)return 2;fclose(f);
 for(unsigned i=0;i<tiles;i++)reference[i]=calc(i);
 if(rte_eal_init(argc,argv)<0||rte_lcore_count()!=17)return 2;
 setvbuf(stdout,NULL,_IONBF,0);dispatch_init(&dispatch,NW,1);
 printf("{\"type\":\"config\",\"tiles\":%u,\"workers\":16,\"model_id\":\"%016lx\",\"reference\":\"bitwise native single-core scores\"}\n",tiles,model.id);
 trial("event",64,10,0);trial("event",256,10,0);trial("event",480,10,0);
 for(unsigned r=1;r<=3;r++){trial("event",256,60,r);trial("direct",0,60,r);}
 dispatch_close(&dispatch);rte_eal_cleanup();sv1_free(&model);free(rgb);free(reference);return 0;
}
