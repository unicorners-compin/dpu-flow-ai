#include "sv1_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static const unsigned specs[11][7]={
 {9,16,3,2,1,1,3},{16,32,3,2,1,1,3},{32,3,1,1,1,0,2},{16,3,1,1,1,0,2},
 {3,16,1,1,1,0,1},{16,16,3,1,2,0,1},{3,16,1,1,1,0,1},{16,3,3,1,2,0,2},
 {3,16,3,2,1,0,3},{16,32,3,2,1,1,3},{32,32,3,2,1,1,3}};
static const unsigned quotas[5][3]={{224,24,8},{192,48,16},{191,17,48},{128,64,64},{64,64,128}};
void sv1_free(struct sv1_model *m){for(unsigned i=0;i<11;i++)free(m->layer[i].w);memset(m,0,sizeof(*m));}
int sv1_load(struct sv1_model *m,const char *path){
 memset(m,0,sizeof(*m));FILE *f=fopen(path,"rb");if(!f)return -1;char magic[8];
 if(fread(magic,1,8,f)!=8||memcmp(magic,"SEMV1B01",8))goto bad;
 for(unsigned k=0;k<11;k++){
  struct sv1_layer *l=&m->layer[k];unsigned a[7];if(fread(a,4,7,f)!=7||memcmp(a,specs[k],sizeof(a)))goto bad;
  l->ci=a[0];l->co=a[1];l->k=a[2];l->stride=a[3];l->up=a[4];l->binary=a[5];l->act=a[6];
  if(fread(l->gain,4,l->co,f)!=l->co||fread(l->bias,4,l->co,f)!=l->co)goto bad;
  unsigned n=l->ci*l->k*l->k,total=n*l->co;
  if(l->binary){for(unsigned j=0;j<total;j++){int v=fgetc(f);if(v!=1&&v!=255)goto bad;if(v==1)l->bits[j/n][(j%n)/64]|=UINT64_C(1)<<((j%n)%64);}}
  else{l->w=malloc(total*sizeof(float));if(!l->w||fread(l->w,4,total,f)!=total)goto bad;for(unsigned j=0;j<total;j++)if(!isfinite(l->w[j]))goto bad;}
  for(unsigned j=0;j<l->co;j++)if(!isfinite(l->gain[j])||!isfinite(l->bias[j]))goto bad;
 }
 if(fread(m->local,4,1378,f)!=1378||fread(m->global,4,4450,f)!=4450||fread(&m->scale,4,1,f)!=1||fgetc(f)!=EOF||!isfinite(m->scale)||m->scale<=0)goto bad;
 for(unsigned i=0;i<1378;i++)if(!isfinite(m->local[i]))goto bad;
 for(unsigned i=0;i<4450;i++)if(!isfinite(m->global[i]))goto bad;
 /* Stable complete-file FNV64 identity; artifact SHA256 is recorded separately. */
 rewind(f);m->id=UINT64_C(14695981039346656037);int c;while((c=fgetc(f))!=EOF)m->id=(m->id^(uint8_t)c)*UINT64_C(1099511628211);
 fclose(f);return 0;
bad:fclose(f);sv1_free(m);return -1;
}
static void layer(const struct sv1_layer *l,const float *in,unsigned h,float *out){
 unsigned full=h*l->up,oh=(full-1)/l->stride+1,n=l->ci*l->k*l->k;
 for(unsigned y=0;y<oh;y++)for(unsigned x=0;x<oh;x++){
  float col[288];uint64_t b[5]={0},mask[5]={0};unsigned index=0;
  for(unsigned c=0;c<l->ci;c++)for(unsigned ky=0;ky<l->k;ky++)for(unsigned kx=0;kx<l->k;kx++,index++){
   int yy=(int)(y*l->stride+ky)-(int)(l->k/2),xx=(int)(x*l->stride+kx)-(int)(l->k/2);
   int valid=yy>=0&&xx>=0&&yy<(int)full&&xx<(int)full;
   float v=valid?in[(c*h+(unsigned)yy/l->up)*h+(unsigned)xx/l->up]:0;col[index]=v;
   if(valid){mask[index/64]|=UINT64_C(1)<<(index%64);if(v>=0)b[index/64]|=UINT64_C(1)<<(index%64);}
  }
  for(unsigned c=0;c<l->co;c++){
   float v=0;
   if(l->binary){int sum=0;for(unsigned j=0;j<(n+63)/64;j++)sum+=__builtin_popcountll(mask[j])-2*__builtin_popcountll((b[j]^l->bits[c][j])&mask[j]);v=(float)sum;}
   else for(unsigned j=0;j<n;j++)v+=col[j]*l->w[c*n+j];
   v=v*l->gain[c]+l->bias[c];if(l->act==1)v=fmaxf(v,0);else if(l->act==2)v=tanhf(v);else if(l->act==3)v=v>=0?1.f:-1.f;
   out[(c*oh+y)*oh+x]=v;
  }
 }
}
void sv1_analyze(const struct sv1_model *m,const uint8_t *rgb,uint8_t *base,float *h){
 float x[9*256];for(unsigned c=0;c<3;c++){unsigned sum=0;for(unsigned p=0;p<256;p++){unsigned v=rgb[p*3+c];sum+=v;for(unsigned t=0;t<3;t++)x[((t*3+c)*256)+p]=v>=64*(t+1)?1.f:-1.f;}base[c]=(uint8_t)((sum+128)/256);}
 layer(&m->layer[0],x,16,h);
}
unsigned sv1_encode(const struct sv1_model *m,const uint8_t *rgb,unsigned mode,uint8_t *out){
 if(mode==2){memcpy(out,rgb,768);return 768;}if(mode>2)return 0;
 float h[1024];uint8_t base[3];sv1_analyze(m,rgb,base,h);return sv1_encode_finish(m,base,h,mode,out);
}
unsigned sv1_encode_finish(const struct sv1_model *m,const uint8_t *base,const float *h,unsigned mode,uint8_t *out){
 if(mode>1)return 0;float v[512],z[192];memcpy(out,base,3);
 unsigned n;if(!mode){layer(&m->layer[1],h,8,v);layer(&m->layer[2],v,4,z);n=48;}else{layer(&m->layer[3],h,8,z);n=192;}
 for(unsigned j=0;j<n;j++)out[3+j]=(uint8_t)(int8_t)lrintf(z[j]*127);return n+3;
}
int sv1_decode_first(const struct sv1_model *m,const uint8_t *data,unsigned bytes,unsigned mode,float *hidden,uint8_t *base){
 if(mode>1||bytes!=(mode?195u:51u))return -1;memcpy(base,data,3);float z[192],v[256];unsigned n=bytes-3;
 for(unsigned i=0;i<n;i++)z[i]=(int8_t)data[3+i]/127.f;
 if(mode)layer(&m->layer[6],z,8,hidden);else{layer(&m->layer[4],z,4,v);layer(&m->layer[5],v,4,hidden);}return 0;
}
void sv1_decode_last(const struct sv1_model *m,const float *hidden,const uint8_t *base,uint8_t *rgb){
 float r[768];layer(&m->layer[7],hidden,8,r);
 for(unsigned c=0;c<3;c++)for(unsigned p=0;p<256;p++){float v=fminf(1,fmaxf(0,base[c]/255.f+r[c*256+p]));rgb[p*3+c]=(uint8_t)floorf(v*255+.5f);}
}
int sv1_decode(const struct sv1_model *m,const uint8_t *data,unsigned bytes,unsigned mode,uint8_t *rgb){
 if(mode==2){if(bytes!=768)return -1;memcpy(rgb,data,768);return 0;}
 float h[1024];uint8_t b[3];if(sv1_decode_first(m,data,bytes,mode,h,b))return -1;sv1_decode_last(m,h,b,rgb);return 0;
}
static double score(const float *g,unsigned i,unsigned mode){return mode?g[i*2+mode-1]:0;}
void sv1_local_score(const struct sv1_model *m,const float *h,const uint8_t *base,unsigned i,float *g){
 float f[40],hidden[32];const float *p=m->local;
 for(unsigned c=0;c<16;c++){float sum=0,mx=-INFINITY;for(unsigned j=0;j<64;j++){float v=h[c*64+j];sum+=v;mx=fmaxf(mx,v);}f[c]=sum/64;f[16+c]=mx;}
 for(unsigned c=0;c<3;c++)f[32+c]=base[c]/255.f;f[35]=(i%16+.5f)/16;f[36]=(i/16+.5f)/16;
 for(unsigned c=0;c<3;c++)f[37+c]=quotas[2][c]/256.f;
 for(unsigned j=0;j<32;j++){float v=0;for(unsigned k=0;k<40;k++)v+=p[j*40+k]*f[k];hidden[j]=tanhf(v+p[1280+j]);}
 for(unsigned j=0;j<2;j++){float v=0;for(unsigned k=0;k<32;k++)v+=p[1312+j*32+k]*hidden[k];g[j]=sinhf(v+p[1376+j])*m->scale;}
}
int sv1_online_load(struct sv1_online *o,const char *path){
 memset(o,0,sizeof(*o));FILE *f=fopen(path,"rb");if(!f)return -1;char magic[8];uint32_t dims[3];
 if(fread(magic,1,8,f)!=8||memcmp(magic,"SV1DP001",8)||fread(dims,4,3,f)!=3||dims[0]!=257||dims[1]!=18||dims[2]!=49){fclose(f);return -1;}
 unsigned n=257*18*49;o->v=malloc(n*sizeof(float));
 if(!o->v||fread(o->v,4,n,f)!=n||fgetc(f)!=EOF)goto bad;
 for(unsigned i=0;i<n;i++)if(!isfinite(o->v[i]))goto bad;
 if(o->v[256*18*49]!=0)goto bad;
 rewind(f);o->id=UINT64_C(14695981039346656037);int c;while((c=fgetc(f))!=EOF)o->id=(o->id^(uint8_t)c)*UINT64_C(1099511628211);fclose(f);return 0;
bad:free(o->v);o->v=NULL;fclose(f);return -1;
}
int sv1_online_choose(const struct sv1_online *o,unsigned i,unsigned w,unsigned r,const float *g){
 if(!o->v||i>=256||w>17||r>48||w+r>256-i||!isfinite(g[0])||!isfinite(g[1]))return -1;
 int action=-1;double best=-INFINITY;unsigned left=255-i;
 for(unsigned a=0;a<3;a++){if((a==1&&!w)||(a==2&&!r))continue;unsigned nw=w-(a==1),nr=r-(a==2);if(nw+nr>left)continue;
  double value=(a?g[a-1]:0)+(double)o->v[((i+1)*18+nw)*49+nr];if(value>best){best=value;action=(int)a;}}
 return action;
}
void sv1_allocate(const float *g,const unsigned *q,uint8_t *a){
 memset(a,0,256);
 for(int mode=2;mode>=1;mode--)for(unsigned k=0;k<q[mode];k++){int best=-1;for(unsigned i=0;i<256;i++)if(!a[i]&&(best<0||score(g,i,mode)>score(g,(unsigned)best,mode)))best=(int)i;if(best>=0)a[best]=(uint8_t)mode;}
 for(unsigned it=0;it<32;it++){
  double best=0;unsigned bi=256,bj=256;
  for(unsigned u=0;u<3;u++)for(unsigned v=u+1;v<3;v++){
   double du=-INFINITY,dv=-INFINITY;unsigned i=256,j=256;
   for(unsigned k=0;k<256;k++){
    if(a[k]==u){double d=score(g,k,v)-score(g,k,u);if(d>du){du=d;i=k;}}
    if(a[k]==v){double d=score(g,k,u)-score(g,k,v);if(d>dv){dv=d;j=k;}}
   }
   if(i==256||j==256)continue;if(i>j){unsigned t=i;i=j;j=t;}double d=du+dv;
   if(d>best||(d==best&&(i<bi||(i==bi&&j<bj)))){best=d;bi=i;bj=j;}
  }
  if(best<=0)break;uint8_t t=a[bi];a[bi]=a[bj];a[bj]=t;
 }
}
int sv1_plan(const struct sv1_model *m,const uint8_t *rgb,unsigned policy,unsigned qi,uint8_t *actions,float *scores,float *cache){
 if(policy>6||qi>4)return -1;
 if(policy<=2){memset(actions,2-policy,256);return 0;}const unsigned *q=quotas[qi];
 if(policy==3||policy==4){
  unsigned order[256];for(unsigned i=0;i<256;i++){unsigned v=0;for(unsigned b=0;b<8;b++)v|=((i>>b)&1)<<(7-b);order[i]=v;}
  if(policy==4){uint32_t state=3101;for(unsigned i=255;i;i--){state^=state<<13;state^=state>>17;state^=state<<5;unsigned j=state%(i+1),t=order[i];order[i]=order[j];order[j]=t;}}
  memset(actions,0,256);for(unsigned i=0;i<q[2];i++)actions[order[i]]=2;for(unsigned i=q[2];i<q[2]+q[1];i++)actions[order[i]]=1;return 0;
 }
 float region[32*256],global[64];
 if(policy==6){
  float *a=malloc(65536*sizeof(float)),*b=malloc(65536*sizeof(float));if(!a||!b){free(a);free(b);return -1;}
  for(unsigned c=0;c<3;c++)for(unsigned y=0;y<128;y++)for(unsigned x=0;x<128;x++){unsigned sum=0;for(unsigned dy=0;dy<2;dy++)for(unsigned dx=0;dx<2;dx++)sum+=rgb[((2*y+dy)*256+2*x+dx)*3+c];a[(c*128+y)*128+x]=sum/(4.f*255);}
  layer(&m->layer[8],a,128,b);layer(&m->layer[9],b,64,a);layer(&m->layer[10],a,32,region);free(a);free(b);
  for(unsigned c=0;c<32;c++){float sum=0,mx=-INFINITY;for(unsigned i=0;i<256;i++){float v=region[c*256+i];sum+=v;mx=fmaxf(mx,v);}global[c]=sum/256;global[32+c]=mx;}
 }
 float gains[512];
 for(unsigned i=0;i<256;i++){
  uint8_t tile[768],base[3];for(unsigned y=0;y<16;y++)memcpy(tile+y*48,rgb+(((i/16)*16+y)*256+(i%16)*16)*3,48);
  float h[1024],f[136],hidden[32];sv1_analyze(m,tile,base,h);
  if(cache)memcpy(cache+i*1024,h,sizeof(h));
  for(unsigned c=0;c<16;c++){float sum=0,mx=-INFINITY;for(unsigned j=0;j<64;j++){float v=h[c*64+j];sum+=v;mx=fmaxf(mx,v);}f[c]=sum/64;f[16+c]=mx;}
  for(unsigned c=0;c<3;c++)f[32+c]=base[c]/255.f;f[35]=(i%16+.5f)/16;f[36]=(i/16+.5f)/16;
  for(unsigned c=0;c<3;c++)f[37+c]=q[c]/256.f;
  unsigned n=policy==6?136:40;const float *p=policy==6?m->global:m->local;
  if(policy==6){for(unsigned c=0;c<32;c++)f[40+c]=region[c*256+i];memcpy(f+72,global,sizeof(global));}
  for(unsigned j=0;j<32;j++){float v=0;for(unsigned k=0;k<n;k++)v+=p[j*n+k]*f[k];hidden[j]=tanhf(v+p[n*32+j]);}
  for(unsigned j=0;j<2;j++){float v=0;for(unsigned k=0;k<32;k++)v+=p[n*32+32+j*32+k]*hidden[k];gains[i*2+j]=sinhf(v+p[n*32+96+j])*m->scale;if(!isfinite(gains[i*2+j]))return -1;}
 }
 if(scores)memcpy(scores,gains,sizeof(gains));sv1_allocate(gains,q,actions);return 0;
}
