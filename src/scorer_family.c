#include "scorer_family.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static int readn(FILE *f,void *v,size_t n){return fread(v,1,n,f)==n?0:-1;}
int family_load(struct family_model *m,const char *path){
 memset(m,0,sizeof(*m));FILE *f=fopen(path,"rb");if(!f)return -1;char magic[8];int head[2];
 if(readn(f,magic,8)||memcmp(magic,"SCOREV01",8)||readn(f,head,8))goto bad;
 m->kind=head[0];m->n=head[1];if(m->kind<0||m->kind>3||m->n<2||m->n>4)goto bad;
 if(m->kind==2&&(readn(f,m->bw,sizeof(m->bw))||readn(f,m->gain,64)||readn(f,m->bias,64)))goto bad;
 for(int i=0;i<m->n;i++){struct family_layer *l=m->layers+i;int d[6];
  if(readn(f,d,sizeof(d)))goto bad;l->ci=d[0];l->co=d[1];l->k=d[2];l->stride=d[3];l->groups=d[4];l->quant=d[5];
  if(l->ci<1||l->ci>40||l->co<1||l->co>32||l->k<1||l->k>3||l->groups<1||l->ci%l->groups)goto bad;
  int count=l->ci/l->groups*l->co*l->k*l->k;
  l->b=malloc(l->co*4);l->scale=malloc(l->co*4);
  if(!l->b||!l->scale||readn(f,&l->input_scale,4)||readn(f,l->b,l->co*4)||readn(f,l->scale,l->co*4))goto bad;
  if(l->quant){l->qw=malloc(count);if(!l->qw||readn(f,l->qw,count))goto bad;}
  else{l->w=malloc(count*4);if(!l->w||readn(f,l->w,count*4))goto bad;}
 }
 if(fgetc(f)!=EOF)goto bad;fclose(f);return 0;
 bad:fclose(f);family_free(m);return -1;
}
void family_free(struct family_model *m){for(int i=0;i<4;i++){free(m->layers[i].w);free(m->layers[i].qw);free(m->layers[i].b);free(m->layers[i].scale);}memset(m,0,sizeof(*m));}
static int8_t quant(float x,float scale){float v=nearbyintf(x/scale);return (int8_t)fmaxf(-127,fminf(127,v));}
static void layer(const struct family_layer *l,const float *in,int size,float *out,int relu){
 int n=(size+2*(l->k/2)-l->k)/l->stride+1,cg=l->ci/l->groups,og=l->co/l->groups;int8_t qi[4096];
 if(l->quant)for(int j=0;j<l->ci*size*size;j++)qi[j]=quant(in[j],l->input_scale);
 for(int o=0;o<l->co;o++)for(int y=0;y<n;y++)for(int x=0;x<n;x++){
  float sum=0;int acc=0;
  for(int c=0;c<cg;c++)for(int ky=0;ky<l->k;ky++)for(int kx=0;kx<l->k;kx++){
   int yy=y*l->stride+ky-l->k/2,xx=x*l->stride+kx-l->k/2;if(yy<0||xx<0||yy>=size||xx>=size)continue;
   int a=((o/og*cg+c)*size+yy)*size+xx,b=((o*cg+c)*l->k+ky)*l->k+kx;
   if(l->quant)acc+=(int)qi[a]*l->qw[b];else sum+=in[a]*l->w[b];
  }
  if(l->quant)sum=acc*(l->input_scale*l->scale[o]);sum+=l->b[o];out[(o*n+y)*n+x]=relu?fminf(6,fmaxf(0,sum)):sum;
 }
}
float family_score(const struct family_model *m,const uint8_t *rgb,unsigned id){
 float x[768],h[1024],tmp[192],feat[37],hidden[32],out;float means[3]={0};int index=0;
 for(int c=0;c<3;c++)for(int p=0;p<256;p++){x[c*256+p]=rgb[p*3+c]/255.f;means[c]+=x[c*256+p];}
 if(m->kind==2){
  uint64_t signs[16]={0};
  for(int y=0;y<8;y++)for(int xx=0;xx<8;xx++){
   uint64_t patch[2]={0},mask[2]={0};unsigned valid=0;
   for(int c=0;c<9;c++)for(int ky=0;ky<3;ky++)for(int kx=0;kx<3;kx++){
    int yy=y*2+ky-1,xxx=xx*2+kx-1,bit=c*9+ky*3+kx;if(yy<0||xxx<0||yy>=16||xxx>=16)continue;
    uint64_t b=UINT64_C(1)<<(bit%64);mask[bit/64]|=b;valid++;
    if(rgb[(yy*16+xxx)*3+c%3]>=64*(c/3+1))patch[bit/64]|=b;
   }
   for(int o=0;o<16;o++){int dot=(int)valid-2*(__builtin_popcountll((patch[0]^m->bw[o][0])&mask[0])+__builtin_popcountll((patch[1]^m->bw[o][1])&mask[1]));if(dot*m->gain[o]+m->bias[o]>=0)signs[o]|=UINT64_C(1)<<(y*8+xx);}
  }
  for(int o=0;o<16;o++){feat[o]=__builtin_popcountll(signs[o])/32.f-1;feat[16+o]=signs[o]?1:-1;}
 }else{
  if(m->kind==3){layer(m->layers,x,16,tmp,1);layer(m->layers+1,tmp,8,h,1);index=2;}
  else{layer(m->layers,x,16,h,1);index=1;}
  for(int o=0;o<16;o++){float sum=0,max=h[o*64];for(int p=0;p<64;p++){sum+=h[o*64+p];if(h[o*64+p]>max)max=h[o*64+p];}feat[o]=sum/64;feat[16+o]=max;}
 }
 for(int c=0;c<3;c++)feat[32+c]=means[c]/256;feat[35]=(id%16+.5f)/16;feat[36]=(id/16+.5f)/16;
 layer(m->layers+index,feat,1,hidden,1);layer(m->layers+index+1,hidden,1,&out,0);return out;
}
