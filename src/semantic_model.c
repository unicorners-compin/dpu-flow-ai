#include "semantic_model.h"
#include <math.h>
#include <string.h>

struct choice {float score;unsigned tile,step;};
static int better(struct choice a,struct choice b) {
    return a.score>b.score || (a.score==b.score && (a.tile<b.tile || (a.tile==b.tile && a.step<b.step)));
}
static void push(struct choice *heap,unsigned *n,struct choice c) {
    unsigned i=(*n)++;while(i){unsigned p=(i-1)/2;if(!better(c,heap[p]))break;heap[i]=heap[p];i=p;}heap[i]=c;
}
static struct choice pop(struct choice *heap,unsigned *n) {
    struct choice r=heap[0],c=heap[--*n];unsigned i=0;
    while(i*2+1<*n){unsigned k=i*2+1;if(k+1<*n && better(heap[k+1],heap[k]))k++;if(!better(heap[k],c))break;heap[i]=heap[k];i=k;}
    if(*n)heap[i]=c;
    return r;
}
int semantic_plan(const struct tile_model *m,const uint8_t *rgb,unsigned w,unsigned h,uint8_t *levels,float *features,float *scores) {
    if(m->format!=4 || !w || !h || w>1024 || h>1024 || w%64 || h%64)return -1;
    unsigned nx=w/16,ny=h/16,n=nx*ny;float global[48],gain[SEMANTIC_MAX_TILES][2];
    for(unsigned c=0;c<3;c++)for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++) {
        uint64_t sum=0;for(unsigned yy=y*h/4;yy<(y+1)*h/4;yy++)for(unsigned xx=x*w/4;xx<(x+1)*w/4;xx++)sum+=rgb[(yy*w+xx)*3+c];
        global[c*16+y*4+x]=(float)sum/((w/4)*(h/4)*255.f);
    }
    for(unsigned i=0;i<n;i++) {
        unsigned ty=i/nx*16,tx=i%nx*16;float f[SEMANTIC_FEATURES],hidden[32];
        for(unsigned c=0;c<3;c++) {
            unsigned total=0,squares=0;
            for(unsigned y=0;y<4;y++)for(unsigned x=0;x<4;x++) {
                unsigned sum=0;
                for(unsigned yy=0;yy<4;yy++)for(unsigned xx=0;xx<4;xx++){unsigned v=rgb[((ty+y*4+yy)*w+tx+x*4+xx)*3+c];sum+=v;total+=v;squares+=v*v;}
                f[c*16+y*4+x]=sum/(16.f*255);
            }
            float mean=total/(256.f*255);f[48+c]=sqrtf(fmaxf(0,squares/(256.f*255*255)-mean*mean));
        }
        f[51]=(i%nx+.5f)/nx;f[52]=(i/nx+.5f)/ny;memcpy(f+53,global,sizeof(global));
        if(features)memcpy(features+i*SEMANTIC_FEATURES,f,sizeof(f));
        for(unsigned j=0;j<32;j++) {
            float v=m->policy_weights[3232+j];for(unsigned k=0;k<SEMANTIC_FEATURES;k++)v+=m->policy_weights[j*SEMANTIC_FEATURES+k]*f[k];hidden[j]=tanhf(v);
        }
        for(unsigned j=0;j<2;j++) {
            float v=m->policy_weights[3328+j];for(unsigned k=0;k<32;k++)v+=m->policy_weights[3264+j*32+k]*hidden[k];
            gain[i][j]=m->policy_mode==3?(f[48]+f[49]+f[50])*(j?.5f:1.f):v;
            if(!isfinite(gain[i][j]))return -1;
        }
        if(scores)memcpy(scores+i*2,gain[i],2*sizeof(float));
    }
    if(m->policy_mode==2){memset(levels,6,n);return 0;}
    struct choice heap[SEMANTIC_MAX_TILES];unsigned size=0;memset(levels,0,n);
    for(unsigned i=0;i<n;i++)push(heap,&size,(struct choice){gain[i][0],i,0});
    for(unsigned k=0;k<n;k++){struct choice c=pop(heap,&size);levels[c.tile]+=6;if(!c.step)push(heap,&size,(struct choice){gain[c.tile][1],c.tile,1});}
    return 0;
}
unsigned semantic_pack(const int8_t *latent,const uint8_t *levels,uint8_t *out) {
    memcpy(out,latent,48);memset(out+48,0,4);unsigned size=52;
    for(unsigned i=0;i<16;i++) {
        if(levels[i]!=0 && levels[i]!=6 && levels[i]!=12)return 0;
        out[48+i/4]|=(levels[i]/6)<<(i%4*2);
        for(unsigned c=0;c<levels[i];c++)out[size++]=(uint8_t)latent[48+c*16+i];
    }
    return size;
}
int semantic_unpack(const uint8_t *data,unsigned bytes,int8_t *latent,uint8_t *levels) {
    if(bytes<52 || bytes>244)return -1;
    unsigned size=52;memset(latent,0,LATENT_BYTES);memcpy(latent,data,48);
    for(unsigned i=0;i<16;i++) {
        unsigned q=(data[48+i/4]>>(i%4*2))&3;if(q==3)return -1;levels[i]=q*6;
        if(size+levels[i]>bytes)return -1;
        for(unsigned c=0;c<levels[i];c++)latent[48+c*16+i]=(int8_t)data[size++];
    }
    return size==bytes?0:-1;
}
void semantic_decode(const struct tile_model *m,const int8_t *latent,const uint8_t *levels,uint8_t *rgb) {
    tile_decode(m,latent,rgb);
    for(unsigned t=0;t<16;t++)if(!levels[t])for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)for(unsigned c=0;c<3;c++)
        rgb[(((t/4*16+y)*64)+t%4*16+x)*3+c]=((const uint8_t*)latent)[c*16+t];
}
