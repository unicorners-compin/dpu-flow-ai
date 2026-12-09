#include "decoder_screen.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

int ds_load(struct ds_model *m,const char *path){
    memset(m,0,sizeof(*m));FILE *f=fopen(path,"rb");if(!f)return -1;
    char magic[8];unsigned flags[3];
    if(fread(magic,1,8,f)!=8||memcmp(magic,"DCSCR001",8)||fread(flags,4,3,f)!=3)goto bad;
    if(flags[0]>1||flags[1]>1||flags[2]>1||(flags[0]&&(flags[1]||flags[2])))goto bad;
    m->original=flags[0];m->binary=flags[1];m->low=flags[2];
    float *parts[]={m->ds,m->dsb,m->dw,m->dwb,m->mid,m->midb,m->tail,m->tailb,m->threshold,m->scale};
    const unsigned sizes[]={48,16,48,16,2304,16,432,3,16,16};
    for(unsigned k=0;k<10;k++){
        if(fread(parts[k],4,sizes[k],f)!=sizes[k])goto bad;
        for(unsigned j=0;j<sizes[k];j++)if(!isfinite(parts[k][j]))goto bad;
    }
    if(fgetc(f)!=EOF)goto bad;
    if(m->binary)for(unsigned c=0;c<16;c++)for(unsigned j=0;j<144;j++){
        float v=m->mid[c*144+j];if(v!=1&&v!=-1)goto bad;
        if(v>0)m->bits[c][j/64]|=UINT64_C(1)<<(j%64);
    }
    fclose(f);return 0;
bad:fclose(f);return -1;
}

/* Common reference FP32 kernel for every arm; no architecture-specific SIMD
 * tuning is credited to a model. Binary kernel uses packed XOR/popcount. */
static void conv(const float *in,unsigned h,unsigned ci,unsigned co,unsigned k,unsigned up,
                 const float *w,const float *bias,float *out){
    unsigned side=h*up,n=ci*k*k;
    for(unsigned y=0;y<side;y++)for(unsigned x=0;x<side;x++){
        float col[144];unsigned j=0;
        for(unsigned c=0;c<ci;c++)for(unsigned ky=0;ky<k;ky++)for(unsigned kx=0;kx<k;kx++,j++){
            int yy=(int)y+(int)ky-(int)(k/2),xx=(int)x+(int)kx-(int)(k/2);
            col[j]=yy<0||xx<0||yy>=(int)side||xx>=(int)side?0:in[(c*h+(unsigned)yy/up)*h+(unsigned)xx/up];
        }
        for(unsigned c=0;c<co;c++){
            float v=0;for(j=0;j<n;j++)v+=col[j]*w[c*n+j];
            out[(c*side+y)*side+x]=v+bias[c];
        }
    }
}
static void expand(const float *in,unsigned h,unsigned channels,float *out){
    for(unsigned c=0;c<channels;c++)for(unsigned y=0;y<h*2;y++)for(unsigned x=0;x<h*2;x++)
        out[(c*h*2+y)*h*2+x]=in[(c*h+y/2)*h+x/2];
}
void ds_first(const struct ds_model *m,const uint8_t *data,unsigned mode,float *out){
    if(mode==2)return;
    float z[192],a[1024],b[1024],v[1024];unsigned h=mode?8:4;
    for(unsigned i=0;i<3*h*h;i++)z[i]=(int8_t)data[3+i]/127.f;
    conv(z,h,3,16,1,1,mode?m->dw:m->ds,mode?m->dwb:m->dsb,a);
    for(unsigned i=0;i<16*h*h;i++)a[i]=fmaxf(a[i],0);
    if(mode){memcpy(out,a,4096);return;}
    if(!m->low){expand(a,4,16,b);h=8;}else memcpy(b,a,1024);
    if(!m->binary)conv(b,h,16,16,3,1,m->mid,m->midb,v);
    else for(unsigned y=0;y<h;y++)for(unsigned x=0;x<h;x++){
        uint64_t bits[3]={0},mask[3]={0};unsigned j=0,valid_count=0;
        for(unsigned c=0;c<16;c++)for(unsigned ky=0;ky<3;ky++)for(unsigned kx=0;kx<3;kx++,j++){
            int yy=(int)y+(int)ky-1,xx=(int)x+(int)kx-1;
            if(yy<0||xx<0||yy>=(int)h||xx>=(int)h)continue;
            mask[j/64]|=UINT64_C(1)<<(j%64);valid_count++;
            if(b[(c*h+(unsigned)yy)*h+(unsigned)xx]>=m->threshold[c])bits[j/64]|=UINT64_C(1)<<(j%64);
        }
        for(unsigned c=0;c<16;c++){
            int sum=(int)valid_count;for(j=0;j<3;j++)sum-=2*__builtin_popcountll((bits[j]^m->bits[c][j])&mask[j]);
            v[(c*h+y)*h+x]=(float)sum*m->scale[c]+m->midb[c];
        }
    }
    for(unsigned i=0;i<16*h*h;i++)v[i]=fmaxf(0,v[i]+(m->original?0:.1f*b[i]));
    if(m->low)expand(v,4,16,out);else memcpy(out,v,4096);
}
void ds_last(const struct ds_model *m,const uint8_t *data,unsigned mode,const float *h,uint8_t *rgb){
    if(mode==2){memcpy(rgb,data,768);return;}
    float r[768];unsigned side=m->low?8:16;
    conv(h,8,16,3,3,m->low?1:2,m->tail,m->tailb,r);
    for(unsigned c=0;c<3;c++)for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++){
        unsigned p=m->low?(y/2)*8+x/2:y*16+x;
        float v=fminf(1,fmaxf(0,data[c]/255.f+tanhf(r[c*side*side+p])));
        rgb[(y*16+x)*3+c]=(uint8_t)floorf(v*255+.5f);
    }
}
