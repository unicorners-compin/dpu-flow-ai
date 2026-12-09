/* Finite, exact-output, same-core replication/stage benchmark. */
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
#include "pipeline_dispatch.h"
#define DEPTH 256
#define NT 4096
#define BINS 20001
struct job {unsigned tile,slot;uint64_t issued,a_ns,b_ns,first_wait,stage_wait,stage_ready;float score[2];} __attribute__((aligned(128)));
struct stat {uint64_t a,b,done,empty,errors;char pad[64];} __attribute__((aligned(128)));
static struct stat stats[17];static struct job jobs[DEPTH];static struct tile_dispatch dispatch;
static struct sv1_model model;static uint8_t *rgb,*states;static float reference[NT][2];
static unsigned workers,packed,stride,first;static _Atomic int begin,stop;
static uint64_t hist[4][BINS];static double seconds=5;
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void part_a(unsigned tile,uint8_t *base,void *h){const uint8_t *x=rgb+(size_t)tile*768;if(packed)scorer_direct_bits(&model,x,base,h);else scorer_direct_f32(&model,x,base,h);}
static void part_b(unsigned tile,const uint8_t *base,void *h,float *g){if(packed)scorer_head_bits(&model,h,base,tile%256,g);else sv1_local_score(&model,h,base,tile%256,g);}
static int worker(void *arg){unsigned port=(unsigned)(uintptr_t)arg;struct stat *s=stats+port;while(!begin)rte_pause();
 while(!stop){struct tile_task t;if(dispatch_take(&dispatch,port,&t)){s->empty++;rte_pause();continue;}struct job *j=t.ptr;uint64_t start=ns();
  if(!first){uint8_t base[3];union {float f[1024];uint64_t b[16];} storage;void *h=packed?(void*)storage.b:(void*)storage.f;part_a(j->tile,base,h);uint64_t mid=ns();part_b(j->tile,base,h,j->score);j->a_ns=mid-start;j->b_ns=ns()-mid;j->first_wait=start-j->issued;j->stage_wait=0;s->a+=j->a_ns;s->b+=j->b_ns;}
  else if(port<=first){uint8_t *state=states+j->slot*stride;part_a(j->tile,state,state+128);j->a_ns=ns()-start;j->first_wait=start-j->issued;s->a+=j->a_ns;j->stage_ready=ns();dispatch_stage(&dispatch,port,&t);continue;}
  else{uint8_t *state=states+j->slot*stride;j->stage_wait=start-j->stage_ready;part_b(j->tile,state,state+128,j->score);j->b_ns=ns()-start;s->b+=j->b_ns;}
  if(memcmp(j->score,reference[j->tile],sizeof(j->score)))s->errors++;s->done++;dispatch_complete(&dispatch,port,&t);
 }return 0;
}
static void observe(unsigned h,uint64_t n){unsigned i=n/1000;if(i>=BINS)i=BINS-1;hist[h][i]++;}
static void quantile(unsigned h,uint64_t n,unsigned pct){uint64_t sum=0,target=(n*pct+99)/100;for(unsigned i=0;i<BINS;i++){sum+=hist[h][i];if(sum>=target){if(i==BINS-1)printf("null");else printf("%u",i+1);return;}}printf("null");}
static void trial(unsigned repr,unsigned allocation,unsigned rep,const char *mapping){packed=repr;first=allocation;stride=(packed?128:4096)+128;free(states);states=first?aligned_alloc(128,DEPTH*stride):NULL;if(first&&!states)rte_exit(2,"state allocation\n");if(states)memset(states,0,DEPTH*stride);memset(stats,0,sizeof(stats));memset(hist,0,sizeof(hist));begin=stop=0;dispatch_map(&dispatch,first);
 unsigned core,p=0;RTE_LCORE_FOREACH_WORKER(core)if(rte_eal_remote_launch(worker,(void*)(uintptr_t)++p,core))rte_exit(1,"launch\n");
 struct job *free_jobs[DEPTH];for(unsigned i=0;i<DEPTH;i++){jobs[i].slot=i;free_jobs[i]=jobs+i;}unsigned free_n=DEPTH,max_inflight=0;
 uint64_t sent=0,done=0,wa=0,wb=0,res=0,retry=0,start=ns(),deadline=start+(uint64_t)(seconds*1e9);begin=1;
 for(;;){while(free_n&&ns()<deadline){struct job *j=free_jobs[free_n-1];j->tile=sent%NT;j->issued=ns();if(dispatch_submit(&dispatch,j)){retry++;break;}free_n--;sent++;if(DEPTH-free_n>max_inflight)max_inflight=DEPTH-free_n;}
  struct job *j;for(unsigned k=0;k<64&&!dispatch_done(&dispatch,(void**)&j);k++){if(j<jobs||j>=jobs+DEPTH||free_n>=DEPTH)rte_exit(2,"bad completion\n");uint64_t soj=ns()-j->issued;observe(0,j->a_ns+j->b_ns);observe(1,j->first_wait);observe(2,j->stage_wait);observe(3,soj);wa+=j->first_wait;wb+=j->stage_wait;res+=soj;done++;free_jobs[free_n++]=j;}
  uint64_t current=ns();if(current>=deadline&&sent==done)break;if(current-start>(uint64_t)((seconds+15)*1e9))rte_exit(2,"drain timeout\n");}
 stop=1;rte_eal_mp_wait_lcore();uint64_t elapsed=ns()-start,A=0,B=0,total=0,errors=0;for(unsigned i=1;i<=workers;i++){A+=stats[i].a;B+=stats[i].b;total+=stats[i].done;errors+=stats[i].errors;}
 printf("{\"type\":\"result\",\"workers\":%u,\"representation\":\"%s\",\"mapping\":\"%s\",\"first_workers\":%u,\"second_workers\":%u,\"rep\":%u,\"activation_bytes\":%u,\"state_stride_bytes\":%u,\"tiles\":%lu,\"seconds\":%.9f,\"input_bps\":%.3f,\"a_mean_us\":%.6f,\"b_mean_us\":%.6f,\"first_wait_us\":%.6f,\"stage_wait_us\":%.6f,\"residence_us\":%.6f,\"max_inflight\":%u,\"enqueue_retries\":%lu,\"errors\":%lu,",workers,packed?"packed":"fp32",mapping,first,first?workers-first:0,rep,packed?128:4096,first?stride:0,total,elapsed/1e9,total*768.*8/(elapsed/1e9),A/(double)total/1000,B/(double)total/1000,wa/(double)total/1000,wb/(double)total/1000,res/(double)total/1000,max_inflight,retry,errors);
 const char *names[]={"compute","first_wait","stage_wait","residence"};for(unsigned h=0;h<4;h++){printf("\"%s_p95_us\":",names[h]);quantile(h,done,95);printf(",\"%s_p99_us\":",names[h]);quantile(h,done,99);printf(",\"%s_overflow\":%lu,",names[h],hist[h][BINS-1]);}
 printf("\"worker_counts\":[");for(unsigned i=1;i<=workers;i++)printf("%s{\"a_ns\":%lu,\"b_ns\":%lu,\"done\":%lu}",i>1?",":"",stats[i].a,stats[i].b,stats[i].done);puts("]}");if(sent!=done||done!=total||errors)rte_exit(2,"exact output failed\n");
}
int main(int argc,char **argv){const char *mp=getenv("TILE_MODEL"),*cp=getenv("TILE_CORPUS");if(!mp||!cp||sv1_load(&model,mp))return 2;FILE *f=fopen(cp,"rb");if(!f)return 2;rgb=malloc(NT*768);if(!rgb||fread(rgb,768,NT,f)!=NT||fgetc(f)!=EOF)return 2;fclose(f);
 setvbuf(stdout,NULL,_IONBF,0);if(rte_eal_init(argc,argv)<0)return 2;workers=rte_lcore_count()-1;if(workers<1||workers>16)return 2;
 if(getenv("PIPELINE_SECONDS"))seconds=atof(getenv("PIPELINE_SECONDS"));if(seconds<=0||seconds>10)return 2;
 for(unsigned i=0;i<NT;i++){uint8_t base[3];float h[1024];sv1_analyze(&model,rgb+(size_t)i*768,base,h);sv1_local_score(&model,h,base,i%256,reference[i]);}
 unsigned predicted[2];for(packed=0;packed<2;packed++){uint64_t A=0,B=0;for(unsigned i=0;i<NT;i++){uint8_t base[3];union {float f[1024];uint64_t b[16];} storage;void *h=packed?(void*)storage.b:(void*)storage.f;float g[2];uint64_t t=ns();part_a(i,base,h);uint64_t mid=ns();part_b(i,base,h,g);A+=mid-t;B+=ns()-mid;if(memcmp(g,reference[i],sizeof(g)))return 3;}
  unsigned best=1;double capacity=0;for(unsigned k=1;k<workers;k++){double a=(double)k/A,b=(double)(workers-k)/B,c=a<b?a:b;if(c>capacity){capacity=c;best=k;}}predicted[packed]=best;
  printf("{\"type\":\"calibration\",\"representation\":\"%s\",\"workers\":%u,\"tiles\":4096,\"a_mean_us\":%.6f,\"b_mean_us\":%.6f,\"predicted_first_workers\":%u,\"predicted_compute_ceiling_bps\":%.3f}\n",packed?"packed":"fp32",workers,A/4096./1000,B/4096./1000,best,capacity*4096*768*8*1e9);
 }
 dispatch_init(&dispatch,workers,1);
 unsigned override=getenv("PIPELINE_FIRST_OVERRIDE")?atoi(getenv("PIPELINE_FIRST_OVERRIDE")):0;
 if(override>=workers)rte_exit(2,"override out of range\n");
 if(workers==1){for(unsigned rep=0;rep<3;rep++)trial(1,0,rep,"replicated");}
 else if(override){for(unsigned rep=0;rep<3;rep++)for(unsigned k=0;k<2;k++)trial((rep+k)%2,override,rep,"handoff_calibrated");}
 else for(unsigned rep=0;rep<3;rep++)for(unsigned k=0;k<2;k++){unsigned repr=(rep+k)%2;for(unsigned j=0;j<3;j++){unsigned mode=(j+rep)%3;unsigned a=mode==0?0:(mode==1?predicted[repr]:workers/2);if(mode==2&&a==predicted[repr])continue;trial(repr,a,rep,mode==0?"replicated":(mode==1?"balanced":"equal_split"));}}
 dispatch_close(&dispatch);rte_eal_cleanup();sv1_free(&model);free(states);free(rgb);return 0;
}
