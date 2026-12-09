#ifndef TILENIC_SCHEDULE_H
#define TILENIC_SCHEDULE_H
#include <stdint.h>
#include <string.h>
#include <math.h>
/* Scores and commitment are owned by the coordinator, never the worker. */
enum { TN_PRIORITY=0,TN_RASTER=1,TN_FULL=2,TN_WINDOW=3,TN_STRIDED=4,
       TN_PREEMPT=5,TN_CENTER=6,TN_PIXEL=7,TN_PIXEL_PREEMPT=8,
       TN_STRIDED_RAW=9,TN_RANDOM=10 };
struct tn_schedule {
 unsigned policy,permutation[256],position[256],heap[256],heap_n;
 unsigned completed_n,committed_n,fallback_count;
 uint8_t completed[256],committed[256];float scores[256];
};
static const unsigned tn_offsets[16][2]={{1,1},{3,3},{1,3},{3,1},{0,0},{2,2},{0,2},{2,0},{1,0},{3,2},{1,2},{3,0},{0,1},{2,3},{0,3},{2,1}};
static inline int tn_preempt(unsigned p){return p==TN_PREEMPT||p==TN_PIXEL_PREEMPT;}
static inline int tn_scored(unsigned p){return p==TN_PRIORITY||p==TN_WINDOW||p==TN_STRIDED||tn_preempt(p)||p==TN_PIXEL;}
static inline uint32_t tn_rng(uint32_t *s){uint32_t x=*s;x^=x<<13;x^=x>>17;x^=x<<5;return *s=x;}
static inline int tn_init(struct tn_schedule *s,unsigned policy,uint32_t seed){
 memset(s,0,sizeof(*s));if(policy>TN_RANDOM)return -1;s->policy=policy;
 for(unsigned i=0;i<256;i++)s->permutation[i]=i;
 if(policy==TN_STRIDED||tn_preempt(policy)||policy==TN_STRIDED_RAW){unsigned n=0;
  for(unsigned k=0;k<16;k++)for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++)s->permutation[n++]=(4*y+tn_offsets[k][0])*16+4*x+tn_offsets[k][1];
 } else if(policy==TN_CENTER){
  int y=7,x=7,dy[4]={0,1,0,-1},dx[4]={1,0,-1,0};unsigned n=0,dir=0;
  s->permutation[n++]=7*16+7;
  for(int len=1;n<256;len++)for(int twice=0;twice<2&&n<256;twice++,dir=(dir+1)%4)for(int j=0;j<len&&n<256;j++){
   y+=dy[dir];x+=dx[dir];if(y>=0&&y<16&&x>=0&&x<16)s->permutation[n++]=(unsigned)(y*16+x);
  }
 } else if(policy==TN_RANDOM){if(!seed)return -1;for(unsigned i=255;i;i--){unsigned j=tn_rng(&seed)%(i+1),v=s->permutation[i];s->permutation[i]=s->permutation[j];s->permutation[j]=v;}}
 uint8_t seen[256]={0};for(unsigned i=0;i<256;i++){unsigned t=s->permutation[i];if(t>=256||seen[t]++)return -1;s->position[t]=i;}return 0;
}
/* Each sum <=65280, sum(square)<=16646400; variance numerator and its
 * Q16 scaling fit uint64_t (<2^48). Final integer key <=196605, exactly FP32. */
static inline uint32_t tn_pixel(const uint8_t *rgb){
 uint64_t red=0,sat=0,sum=0,square=0;
 for(unsigned i=0;i<256;i++){
  unsigned r=rgb[3*i],g=rgb[3*i+1],b=rgb[3*i+2];int e=2*(int)r-(int)g-(int)b;
  unsigned hi=r>g?r:g,lo=r<g?r:g;hi=hi>b?hi:b;lo=lo<b?lo:b;
  unsigned y=(77*r+150*g+29*b)>>8;red+=e>0?(unsigned)e:0;sat+=hi-lo;sum+=y;square+=(uint64_t)y*y;
 }
 uint64_t variance=256*square-sum*sum;
 return (uint32_t)(red*65535/130560+sat*65535/65280+variance*65535/UINT64_C(4261478400));
}
static inline int tn_better(const struct tn_schedule *s,unsigned a,unsigned b){return s->scores[a]>s->scores[b]||(s->scores[a]==s->scores[b]&&a<b);}
static inline void tn_push(struct tn_schedule *s,unsigned t){unsigned i=s->heap_n++;while(i){unsigned p=(i-1)/2;if(!tn_better(s,t,s->heap[p]))break;s->heap[i]=s->heap[p];i=p;}s->heap[i]=t;}
static inline unsigned tn_pop(struct tn_schedule *s){unsigned out=s->heap[0],v=s->heap[--s->heap_n],i=0;
 while(2*i+1<s->heap_n){unsigned k=2*i+1;if(k+1<s->heap_n&&tn_better(s,s->heap[k+1],s->heap[k]))k++;if(!tn_better(s,s->heap[k],v))break;s->heap[i]=s->heap[k];i=k;}if(s->heap_n)s->heap[i]=v;return out;
}
static inline int tn_complete(struct tn_schedule *s,unsigned tile,float score){
 if(tile>=256||s->completed[tile]||!isfinite(score))return -1;
 s->scores[tile]=score;s->completed[tile]=1;s->completed_n++;
 if(tn_preempt(s->policy)&&!s->committed[tile])tn_push(s,tile);return 0;
}
/* Return: tile, -1=no eligible tile, -2=all committed. No future score read. */
static inline int tn_choose(struct tn_schedule *s){
 if(s->committed_n==256)return -2;
 unsigned p=s->policy,rank=s->committed_n;
 if(tn_preempt(p)){
  for(unsigned k=0;k<16;k++)if(!s->completed[s->permutation[k]])return -1;
  while(s->heap_n&&s->committed[s->heap[0]])tn_pop(s);
  if(s->heap_n)return (int)s->heap[0];
  for(unsigned i=0;i<256;i++)if(!s->committed[s->permutation[i]])return (int)s->permutation[i];
 } else if(p==TN_PRIORITY||p==TN_PIXEL){
  if(s->completed_n!=256)return -1;
  int best=-1;for(unsigned t=0;t<256;t++)if(!s->committed[t]&&(best<0||tn_better(s,t,(unsigned)best)))best=(int)t;return best;
 } else if(p==TN_WINDOW||p==TN_STRIDED){
  unsigned first=rank/16*16;int best=-1;
  for(unsigned i=first;i<first+16;i++){unsigned t=s->permutation[i];if(!s->completed[t])return -1;if(!s->committed[t]&&(best<0||tn_better(s,t,(unsigned)best)))best=(int)t;}return best;
 } else {
  unsigned t=s->permutation[rank];return s->completed[t]?(int)t:-1;
 }
 return -1;
}
static inline int tn_commit(struct tn_schedule *s,unsigned t){
 if(t>=256||s->committed[t]||tn_choose(s)!=(int)t)return -1;
 if(!s->completed[t]){if(!tn_preempt(s->policy))return -1;s->fallback_count++;}
 s->committed[t]=1;s->committed_n++;
 if(tn_preempt(s->policy)&&s->heap_n&&s->heap[0]==t)tn_pop(s);
 return 0;
}
#endif
