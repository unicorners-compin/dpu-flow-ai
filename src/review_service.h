#ifndef REVIEW_SERVICE_H
#define REVIEW_SERVICE_H
#include <stdint.h>
#include <stdio.h>
#include <limits.h>
/* Piecewise constant, periodic service. Idle capacity is never banked. */
struct review_trace {unsigned n;uint64_t duration[1024],rate[1024],period;};
static int review_trace_load(const char *path,struct review_trace *traces){
 FILE *f=fopen(path,"r");if(!f)return -1;unsigned id;unsigned long long us,bps;int rc;
 while((rc=fscanf(f,"%u %llu %llu",&id,&us,&bps))==3){
  if(id<1||id>4||!us||us>60000000||bps>1000000000||traces[id].n>=1024){fclose(f);return -1;}
  struct review_trace *t=&traces[id];t->duration[t->n]=us*1000;t->rate[t->n++]=bps;t->period+=us*1000;
 }
 fclose(f);if(rc!=EOF)return -1;
 for(id=1;id<=4;id++){int nonzero=0;for(unsigned j=0;j<traces[id].n;j++)nonzero|=traces[id].rate[j]>0;if(!nonzero)return -1;}
 return 0;
}
static uint64_t review_service_end(const struct review_trace *t,uint64_t start,uint64_t bits){
 uint64_t pos=start%t->period,cur=start;unsigned j=0;
 while(pos>=t->duration[j])pos-=t->duration[j++];
 __uint128_t need=(__uint128_t)bits*1000000000;
 while(need){uint64_t span=t->duration[j]-pos;__uint128_t available=(__uint128_t)span*t->rate[j];
  if(t->rate[j]&&available>=need)return cur+(uint64_t)((need+t->rate[j]-1)/t->rate[j]);
  need-=available;cur+=span;j=(j+1)%t->n;pos=0;
 }
 return cur;
}
#endif
