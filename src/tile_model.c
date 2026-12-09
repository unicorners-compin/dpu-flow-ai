#include "tile_model.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#ifdef TILE_PROFILE
#include <time.h>
uint64_t tile_layer_ns[16],tile_layer_calls[16];
#ifdef TILE_COMPONENT_PROFILE
uint64_t tile_conv_ns[16],tile_activation_ns[16];
#endif
static uint64_t profile_ns(void) {struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
#endif
#ifdef __aarch64__
#include <arm_neon.h>
#endif

static float dotf(const float *a, const float *b, unsigned n) {
    float sum=0; unsigned i=0;
#ifdef __aarch64__
    float32x4_t v=vdupq_n_f32(0);
    for (;i+4<=n;i+=4) v=vmlaq_f32(v,vld1q_f32(a+i),vld1q_f32(b+i));
    sum=vaddvq_f32(v);
#endif
    for (;i<n;i++) sum+=a[i]*b[i];
    return sum;
}
static int doti(const int16_t *a,const int16_t *b,unsigned n) {
    int sum=0; unsigned i=0;
#ifdef __aarch64__
    int32x4_t v=vdupq_n_s32(0);
    for (;i+4<=n;i+=4) v=vmlal_s16(v,vld1_s16(a+i),vld1_s16(b+i));
    sum=vaddvq_s32(v);
#endif
    for (;i<n;i++) sum+=a[i]*b[i];
    return sum;
}
static float apply_activation(float x,unsigned act) {
    if(act==1) return fminf(1,fmaxf(0,x));
    if(act==2) return tanhf(x);
    if(act==3) return 1/(1+expf(-x));
    return x;
}
static float activate(float x,unsigned act) {
#ifdef TILE_COMPONENT_PROFILE
    (void)act;return x;
#else
    return apply_activation(x,act);
#endif
}
int tile_model_load(struct tile_model *m,const char *path) {
    memset(m,0,sizeof(*m));
    FILE *f=fopen(path,"rb"); if(!f)return -1;
    uint32_t id=2166136261u; int c;
    while((c=fgetc(f))!=EOF) id=(id^(uint8_t)c)*16777619u;
    rewind(f); char magic[8];
    if(fread(magic,1,8,f)!=8 || (memcmp(magic,"TILEAE2\0",8) && memcmp(magic,"TILEAE3\0",8) &&
       (memcmp(magic,"TILEAE4",7) || magic[7]<1 || magic[7]>3)) ||
       fread(&m->count,4,1,f)!=1 || fread(&m->split,4,1,f)!=1 ||
       m->count<4 || m->count>16 || m->split<1 || m->split>=m->count) goto bad;
    m->format=(unsigned)(magic[6]-'0');m->policy_mode=m->format==4?(unsigned)magic[7]:0;
    unsigned channels=3,h=m->format==4?16:64;
    for(unsigned i=0;i<m->count;i++) {
        struct tile_layer *l=&m->layers[i]; uint32_t meta[9];
        if(fread(meta,4,9,f)!=9 || fread(&l->scale,4,1,f)!=1)goto bad;
        l->ci=meta[0];l->co=meta[1];l->k=meta[2];l->stride=meta[3];l->groups=meta[4];
        l->up=meta[5];l->act=meta[6];l->mode=meta[7];l->signed_input=meta[8];
        if(l->ci!=channels || !l->co || l->co>16 || (l->k!=1 && l->k!=3) ||
           (l->stride!=1 && l->stride!=2) || (l->up!=1 && l->up!=2) ||
           !l->groups || l->ci%l->groups || l->co%l->groups ||
           l->act>3 || l->mode>2 || l->signed_input>1 || !isfinite(l->scale) || l->scale<=0)goto bad;
        unsigned n=l->ci/l->groups*l->k*l->k,total=n*l->co;
        if(total>2304 || fread(l->bias,4,l->co,f)!=l->co)goto bad;
        for(unsigned j=0;j<l->co;j++)if(!isfinite(l->bias[j]))goto bad;
        if(!l->mode) {
            if(fread(l->weights,4,total,f)!=total)goto bad;
            for(unsigned j=0;j<total;j++)if(!isfinite(l->weights[j]))goto bad;
        } else {
            for(unsigned j=0;j<total;j++) {
                int8_t q; if(fread(&q,1,1,f)!=1)goto bad;
                if(l->mode==2 && q!=1 && q!=-1)goto bad;
                l->quant[j]=q;
                if(q>0)l->bits[j/n][(j%n)/64]|=UINT64_C(1)<<((j%n)%64);
            }
        }
        if(l->mode==2 && l->groups==1 && l->k==3 && (l->ci==8 || l->ci==16)) {
            for(unsigned co=0;co<l->co;co++) {
                for(unsigned pixel=0;pixel<9;pixel++)for(unsigned ci=0;ci<l->ci;ci++) {
                    unsigned bit=pixel*l->ci+ci;
                    if(l->quant[co*n+ci*9+pixel]>0)
                        l->packed_bits[co][bit/64]|=UINT64_C(1)<<(bit%64);
                }
                for(int sum=-(int)n;sum<=(int)n;sum++) {
                    float value=l->bias[co];value+=(float)sum*l->scale;
                    l->binary_values[co][sum+(int)n]=activate(value,l->act);
                }
            }
        }
        channels=l->co; h=(h*l->up-1)/l->stride+1;
        if(h>64 || (i+1==m->split && (h!=(m->format==4?1u:4u) || channels!=(m->format==4?12u:m->format==3?13u:16u))))goto bad;
    }
    if(channels!=3 || h!=(m->format==4?16u:64u))goto bad;
    if(m->format==4) {
        if(fread(m->policy_weights,4,3330,f)!=3330)goto bad;
        for(unsigned i=0;i<3330;i++)if(!isfinite(m->policy_weights[i]))goto bad;
    }
    if(fgetc(f)!=EOF)goto bad;
    m->id=id;fclose(f);return 0;
bad:
    fclose(f);memset(m,0,sizeof(*m));return -1;
}

static unsigned layer_reference(const struct tile_layer *l,const float *in,unsigned h,float *out) {
    unsigned full=h*l->up,oh=(full-1)/l->stride+1,n=l->ci/l->groups*l->k*l->k;
    unsigned per=l->ci/l->groups, cop=l->co/l->groups;
    for(unsigned g=0;g<l->groups;g++)for(unsigned y=0;y<oh;y++)for(unsigned x=0;x<oh;x++) {
        float col[144];int16_t qi[144];uint64_t bits[3]={0},mask[3]={0};unsigned index=0;
        for(unsigned ci=0;ci<per;ci++)for(unsigned ky=0;ky<l->k;ky++)for(unsigned kx=0;kx<l->k;kx++,index++) {
            int sy=(int)(y*l->stride+ky)-(int)(l->k/2),sx=(int)(x*l->stride+kx)-(int)(l->k/2);
            int valid=sy>=0 && sx>=0 && sy<(int)full && sx<(int)full;
            float v=valid?in[((g*per+ci)*h+(unsigned)sy/l->up)*h+(unsigned)sx/l->up]:0;
            col[index]=v;
            if(l->mode==1)qi[index]=(int16_t)lrintf(fminf(1,fmaxf(l->signed_input?-1:0,v))*(l->signed_input?127:255));
            if(l->mode==2 && valid) {
                mask[index/64]|=UINT64_C(1)<<(index%64);
                if(v>=0)bits[index/64]|=UINT64_C(1)<<(index%64);
            }
        }
        for(unsigned co=g*cop;co<(g+1)*cop;co++) {
            float v=l->bias[co];
            if(l->mode==0)v+=dotf(col,l->weights+co*n,n);
            else if(l->mode==1)v+=(float)doti(qi,l->quant+co*n,n)*l->scale/(l->signed_input?127:255);
            else {
                int sum=0;
                for(unsigned word=0;word<3;word++)
                    sum+=__builtin_popcountll(mask[word])-2*__builtin_popcountll((bits[word]^l->bits[co][word])&mask[word]);
                v+=(float)sum*l->scale;
            }
            out[(co*oh+y)*oh+x]=activate(v,l->act);
        }
    }
    return oh;
}
/* Expand nearest-neighbor upsampling and zero padding once per layer. SIMD
 * lanes are adjacent output pixels, avoiding per-pixel gather/division and
 * horizontal dot reductions. Quantized layers retain the reference kernel. */
static unsigned layer_spatial(const struct tile_layer *l,const float *in,unsigned h,float *out) {
    unsigned full=h*l->up,pad=l->k/2,pitch=full+2*pad;
    unsigned oh=(full-1)/l->stride+1,per=l->ci/l->groups,cop=l->co/l->groups;
    float expanded[16*66*66];
    memset(expanded,0,l->ci*pitch*pitch*sizeof(float));
    for(unsigned c=0;c<l->ci;c++)for(unsigned y=0;y<full;y++)for(unsigned x=0;x<full;x++)
        expanded[(c*pitch+y+pad)*pitch+x+pad]=in[(c*h+y/l->up)*h+x/l->up];
    for(unsigned co=0;co<l->co;co++)for(unsigned y=0;y<oh;y++) {
        unsigned x=0,first=(co/cop)*per,n=per*l->k*l->k;
#ifdef __aarch64__
        for(;x+4<=oh;x+=4) {
            float32x4_t v=vdupq_n_f32(0);unsigned wi=0;
            for(unsigned ci=0;ci<per;ci++)for(unsigned ky=0;ky<l->k;ky++)for(unsigned kx=0;kx<l->k;kx++,wi++) {
                const float *p=expanded+((first+ci)*pitch+y*l->stride+ky)*pitch+x*l->stride+kx;
                float32x4_t q=l->stride==1?vld1q_f32(p):vld2q_f32(p).val[0];
                v=vmlaq_n_f32(v,q,l->weights[co*n+wi]);
            }
            float values[4];vst1q_f32(values,v);
            for(unsigned j=0;j<4;j++)out[(co*oh+y)*oh+x+j]=activate(values[j]+l->bias[co],l->act);
        }
#endif
        for(;x<oh;x++) {
            float v=0;unsigned wi=0;
            for(unsigned ci=0;ci<per;ci++)for(unsigned ky=0;ky<l->k;ky++)for(unsigned kx=0;kx<l->k;kx++,wi++)
                v+=expanded[((first+ci)*pitch+y*l->stride+ky)*pitch+x*l->stride+kx]*l->weights[co*n+wi];
            out[(co*oh+y)*oh+x]=activate(v+l->bias[co],l->act);
        }
    }
    return oh;
}
/* Four output channels reuse each input vector. Each accumulator keeps the
 * same ci/ky/kx order as the spatial kernel. Eligible encoder layers only. */
static void encoder_row(const struct tile_layer *l,const float *rows[3],unsigned channel_step,
                        unsigned oh,float *out,unsigned output_step) {
    unsigned n=l->ci*9,co=0;
#ifdef __aarch64__
    for(;co+4<=l->co;co+=4)for(unsigned x=0;x<oh;x+=4) {
        float32x4_t v0=vdupq_n_f32(0),v1=v0,v2=v0,v3=v0;unsigned wi=0;
        for(unsigned ci=0;ci<l->ci;ci++)for(unsigned ky=0;ky<3;ky++)for(unsigned kx=0;kx<3;kx++,wi++) {
            float32x4_t q=vld2q_f32(rows[ky]+ci*channel_step+2*x+kx).val[0];
            v0=vmlaq_n_f32(v0,q,l->weights[co*n+wi]);
            v1=vmlaq_n_f32(v1,q,l->weights[(co+1)*n+wi]);
            v2=vmlaq_n_f32(v2,q,l->weights[(co+2)*n+wi]);
            v3=vmlaq_n_f32(v3,q,l->weights[(co+3)*n+wi]);
        }
        float values[4][4];vst1q_f32(values[0],v0);vst1q_f32(values[1],v1);
        vst1q_f32(values[2],v2);vst1q_f32(values[3],v3);
        for(unsigned c=0;c<4;c++)for(unsigned j=0;j<4;j++)
            out[(co+c)*output_step+x+j]=activate(values[c][j]+l->bias[co+c],l->act);
    }
    for(;co<l->co;co++)for(unsigned x=0;x<oh;x+=4) {
        float32x4_t v=vdupq_n_f32(0);unsigned wi=0;
        for(unsigned ci=0;ci<l->ci;ci++)for(unsigned ky=0;ky<3;ky++)for(unsigned kx=0;kx<3;kx++,wi++)
            v=vmlaq_n_f32(v,vld2q_f32(rows[ky]+ci*channel_step+2*x+kx).val[0],l->weights[co*n+wi]);
        float values[4];vst1q_f32(values,v);
        for(unsigned j=0;j<4;j++)out[co*output_step+x+j]=activate(values[j]+l->bias[co],l->act);
    }
#else
    for(;co<l->co;co++)for(unsigned x=0;x<oh;x++) {
        float v=0;unsigned wi=0;
        for(unsigned ci=0;ci<l->ci;ci++)for(unsigned ky=0;ky<3;ky++)for(unsigned kx=0;kx<3;kx++,wi++)
            v+=rows[ky][ci*channel_step+2*x+kx]*l->weights[co*n+wi];
        out[co*output_step+x]=activate(v+l->bias[co],l->act);
    }
#endif
}
static int reuse_eligible(const struct tile_layer *l,unsigned h) {
    return !l->mode && l->groups==1 && l->k==3 && l->stride==2 && l->up==1 && h>=8 && !(h%8);
}
static unsigned layer_reuse(const struct tile_layer *l,const float *in,unsigned h,float *out) {
    unsigned pitch=h+2,oh=h/2;float padded[16*66*66];
    memset(padded,0,l->ci*pitch*pitch*sizeof(float));
    for(unsigned ci=0;ci<l->ci;ci++)for(unsigned y=0;y<h;y++)
        memcpy(padded+(ci*pitch+y+1)*pitch+1,in+(ci*h+y)*h,h*sizeof(float));
    for(unsigned y=0;y<oh;y++) {
        const float *rows[3]={padded+2*y*pitch,padded+(2*y+1)*pitch,padded+(2*y+2)*pitch};
        encoder_row(l,rows,pitch*pitch,oh,out+y*oh,oh*oh);
    }
    return oh;
}
/* Nearest-neighbor 2x upsampling followed by a 3x3 convolution repeats input
 * samples. For each output parity, sum repeated weights into a 2x2 kernel on
 * the low-resolution grid. Zero padding is retained, including image edges. */
static unsigned layer_phase(const struct tile_layer *l,const float *in,unsigned h,float *out) {
    unsigned pitch=h+2,oh=h*2,per=l->ci/l->groups,cop=l->co/l->groups;
    float padded[16*34*34],weights[4][1024];
    memset(padded,0,l->ci*pitch*pitch*sizeof(float));
    memset(weights,0,sizeof(weights));
    for(unsigned ci=0;ci<l->ci;ci++)for(unsigned y=0;y<h;y++)
        memcpy(padded+(ci*pitch+y+1)*pitch+1,in+(ci*h+y)*h,h*sizeof(float));
    for(unsigned py=0;py<2;py++)for(unsigned px=0;px<2;px++)
        for(unsigned co=0;co<l->co;co++)for(unsigned ci=0;ci<per;ci++)
            for(unsigned ky=0;ky<3;ky++)for(unsigned kx=0;kx<3;kx++) {
                unsigned dy=py?ky/2:(ky+1)/2,dx=px?kx/2:(kx+1)/2;
                weights[py*2+px][(co*per+ci)*4+dy*2+dx]+=l->weights[(co*per+ci)*9+ky*3+kx];
            }
    for(unsigned co=0;co<l->co;co++)for(unsigned py=0;py<2;py++)for(unsigned px=0;px<2;px++)
        for(unsigned y=0;y<h;y++) {
            unsigned x=0,first=co/cop*per;
#ifdef __aarch64__
            for(;x+4<=h;x+=4) {
                float32x4_t v=vdupq_n_f32(0);
                for(unsigned ci=0;ci<per;ci++) {
                    const float *p=padded+((first+ci)*pitch+y+py)*pitch+x+px;
                    const float *w=weights[py*2+px]+(co*per+ci)*4;
                    v=vmlaq_n_f32(v,vld1q_f32(p),w[0]);
                    v=vmlaq_n_f32(v,vld1q_f32(p+1),w[1]);
                    v=vmlaq_n_f32(v,vld1q_f32(p+pitch),w[2]);
                    v=vmlaq_n_f32(v,vld1q_f32(p+pitch+1),w[3]);
                }
                float values[4];vst1q_f32(values,v);
                for(unsigned j=0;j<4;j++)out[(co*oh+2*y+py)*oh+2*(x+j)+px]=activate(values[j]+l->bias[co],l->act);
            }
#endif
            for(;x<h;x++) {
                float v=0;
                for(unsigned ci=0;ci<per;ci++) {
                    const float *p=padded+((first+ci)*pitch+y+py)*pitch+x+px;
                    const float *w=weights[py*2+px]+(co*per+ci)*4;
                    v+=p[0]*w[0];v+=p[1]*w[1];v+=p[pitch]*w[2];v+=p[pitch+1]*w[3];
                }
                out[(co*oh+2*y+py)*oh+2*x+px]=activate(v+l->bias[co],l->act);
            }
        }
    return oh;
}
/* Pack each input pixel once, before expanding nearest-neighbor sampling.
 * Spatial-major channel words reduce patch construction from ci*9 scalar
 * float tests to nine packed loads. Padding remains masked out of the sum.
 * The dot product is integral in [-ci*9,ci*9]; the cached activation uses the
 * identical bias/scale/activation expression, without an approximation. */
static unsigned layer_binary_packed(const struct tile_layer *l,const float *in,unsigned h,float *out) {
    unsigned full=h*l->up,pitch=full+2,oh=(full-1)/l->stride+1;
    unsigned ci=l->ci,n=ci*9;uint16_t signs[66*66];
    memset(signs,0,pitch*pitch*sizeof(*signs));
    for(unsigned y=0;y<h;y++)for(unsigned x=0;x<h;x++) {
        uint16_t word=0;
        for(unsigned c=0;c<ci;c++)if(in[(c*h+y)*h+x]>=0)word|=(uint16_t)(1u<<c);
        for(unsigned dy=0;dy<l->up;dy++)for(unsigned dx=0;dx<l->up;dx++)
            signs[(y*l->up+dy+1)*pitch+x*l->up+dx+1]=word;
    }
    uint64_t channel_mask=(UINT64_C(1)<<ci)-1;
    for(unsigned y=0;y<oh;y++)for(unsigned x=0;x<oh;x++) {
        uint64_t words[3]={0},mask[3]={0};unsigned valid_count=0;
        for(unsigned ky=0;ky<3;ky++)for(unsigned kx=0;kx<3;kx++) {
            unsigned sy=y*l->stride+ky,sx=x*l->stride+kx,bit=(ky*3+kx)*ci;
            unsigned w=bit/64,shift=bit%64;
            words[w]|=(uint64_t)signs[sy*pitch+sx]<<shift;
            if(sy>0 && sy<=full && sx>0 && sx<=full) {
                mask[w]|=channel_mask<<shift;valid_count+=ci;
            }
        }
#ifdef __aarch64__
        uint64x2_t a=vld1q_u64(words),valid=vld1q_u64(mask);
#endif
        for(unsigned co=0;co<l->co;co++) {
            unsigned differences;
#ifdef __aarch64__
            uint64x2_t d=vandq_u64(veorq_u64(a,vld1q_u64(l->packed_bits[co])),valid);
            differences=vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(d)));
#else
            differences=__builtin_popcountll((words[0]^l->packed_bits[co][0])&mask[0])+
                        __builtin_popcountll((words[1]^l->packed_bits[co][1])&mask[1]);
#endif
            if(ci==16)differences+=__builtin_popcountll((words[2]^l->packed_bits[co][2])&mask[2]);
            int sum=(int)valid_count-2*(int)differences;
            out[(co*oh+y)*oh+x]=l->binary_values[co][sum+(int)n];
        }
    }
    return oh;
}

static unsigned layer_run(const struct tile_layer *l,const float *in,unsigned h,float *out,unsigned spatial,unsigned index) {
#ifdef TILE_PROFILE
    uint64_t started=profile_ns();
#else
    (void)index;
#endif
    unsigned oh;
    if(spatial>=5 && l->mode==2 && l->groups==1 && l->k==3 && (l->ci==8 || l->ci==16))
        oh=layer_binary_packed(l,in,h,out);
    else if(spatial>=3 && reuse_eligible(l,h))oh=layer_reuse(l,in,h,out);
    else if(spatial>=2 && !l->mode && l->up==2 && l->stride==1 && l->k==3)
        oh=layer_phase(l,in,h,out);
    else oh=spatial && !l->mode?layer_spatial(l,in,h,out):layer_reference(l,in,h,out);
#ifdef TILE_COMPONENT_PROFILE
    uint64_t after_conv=profile_ns();
    for(unsigned j=0;j<l->co*oh*oh;j++)out[j]=apply_activation(out[j],l->act);
    tile_conv_ns[index]+=after_conv-started;
    tile_activation_ns[index]+=profile_ns()-after_conv;
#endif
#ifdef TILE_PROFILE
    tile_layer_ns[index]+=profile_ns()-started;tile_layer_calls[index]++;
#endif
    return oh;
}
static void encode_full(const struct tile_model *m,const uint8_t *rgb,int8_t *latent) {
    float a[65536],b[65536],*in=a,*out=b;unsigned h=64;
    for(unsigned c=0;c<3;c++)for(unsigned j=0;j<4096;j++)in[c*4096+j]=rgb[j*3+c]/255.0f;
    if(m->format==3) {
        for(unsigned c=0;c<3;c++)for(unsigned by=0;by<4;by++)for(unsigned bx=0;bx<4;bx++) {
            unsigned sum=0;
            for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)sum+=rgb[((by*16+y)*64+bx*16+x)*3+c];
            unsigned value=(sum+128)/256;
            ((uint8_t*)latent)[c*16+by*4+bx]=(uint8_t)value;
            for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)in[c*4096+(by*16+y)*64+bx*16+x]-=value/255.0f;
        }
    }
    for(unsigned i=0;i<m->split;i++) {
        const struct tile_layer *l=&m->layers[i];
        if(m->spatial_kernel>=6 && !l->mode && l->act==2 && i+1<m->split && m->layers[i+1].mode==2) {
            /* The next layer consumes only >=0. tanhf preserves this predicate
             * for finite inputs, including signed zero; no latent boundary is
             * skipped. Keep the shared model immutable for parallel inference. */
            struct tile_layer sign_input=*l;sign_input.act=0;
            h=layer_run(&sign_input,in,h,out,m->spatial_kernel,i);
        } else h=layer_run(l,in,h,out,m->spatial_kernel,i);
        float *tmp=in;in=out;out=tmp;
    }
    for(unsigned i=0;i<(m->format==3?208u:256u);i++)latent[i+(m->format==3?48:0)]=(int8_t)lrintf(fminf(1,fmaxf(-1,in[i]))*127);
}
/* Row producer: three cached rows at each encoder stage, including RGB input.
 * Still called with a complete 64x64 block; no packet-arrival overlap is claimed. */
struct row_encoder {
    const struct tile_model *model;
    const uint8_t *rgb;
    uint8_t base[48];
    unsigned h[5],channels[5],offset[5];
    int cached[5][3];
    float storage[4096],zero[16*66];
};
static const float *produce_row(struct row_encoder *s,unsigned stage,int y) {
    if(y<0 || y>=(int)s->h[stage])return s->zero;
    unsigned slot=(unsigned)y%3,pitch=s->h[stage]+2;
    float *out=s->storage+s->offset[stage]+slot*s->channels[stage]*pitch;
    if(s->cached[stage][slot]==y)return out;
    if(!stage) {
        for(unsigned c=0;c<3;c++)for(unsigned x=0;x<64;x++) {
            float v=s->rgb[((unsigned)y*64+x)*3+c]/255.0f;
            if(s->model->format==3)v-=s->base[c*16+((unsigned)y/16)*4+x/16]/255.0f;
            out[c*pitch+x+1]=v;
        }
    } else {
        const float *rows[3];
        for(unsigned k=0;k<3;k++)rows[k]=produce_row(s,stage-1,2*y+(int)k-1);
#ifdef TILE_PROFILE
        uint64_t started=profile_ns();
#endif
        encoder_row(&s->model->layers[stage-1],rows,s->h[stage-1]+2,s->h[stage],out+1,pitch);
#ifdef TILE_PROFILE
        tile_layer_ns[stage-1]+=profile_ns()-started;
#endif
    }
    s->cached[stage][slot]=y;return out;
}
static int row_eligible(const struct tile_model *m) {
    if(m->split!=4)return 0;
    for(unsigned i=0,h=64;i<4;i++,h/=2)if(!reuse_eligible(&m->layers[i],h))return 0;
    return 1;
}
static void encode_rows(const struct tile_model *m,const uint8_t *rgb,int8_t *latent) {
    struct row_encoder s={.model=m,.rgb=rgb};unsigned used=0;
    for(unsigned i=0;i<5;i++) {
        s.h[i]=64u>>i;s.channels[i]=i?m->layers[i-1].co:3;s.offset[i]=used;
        used+=3*s.channels[i]*(s.h[i]+2);
        for(unsigned j=0;j<3;j++)s.cached[i][j]=-1;
    }
    /* Maximum supported shape requires 3858 floats in the 4096-float arena. */
    if(m->format==3)for(unsigned c=0;c<3;c++)for(unsigned by=0;by<4;by++)for(unsigned bx=0;bx<4;bx++) {
        unsigned sum=0;
        for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)sum+=rgb[((by*16+y)*64+bx*16+x)*3+c];
        s.base[c*16+by*4+bx]=(uint8_t)((sum+128)/256);
    }
    if(m->format==3)memcpy(latent,s.base,48);
    for(unsigned y=0;y<4;y++) {
        const float *row=produce_row(&s,4,(int)y);
        for(unsigned c=0;c<s.channels[4];c++)for(unsigned x=0;x<4;x++)
            latent[(m->format==3?48:0)+c*16+y*4+x]=(int8_t)lrintf(fminf(1,fmaxf(-1,row[c*6+x+1]))*127);
    }
#ifdef TILE_PROFILE
    for(unsigned i=0;i<4;i++)tile_layer_calls[i]++;
#endif
}
void tile_encode(const struct tile_model *m,const uint8_t *rgb,int8_t *latent) {
    if(m->format==4) {
        memset(latent,0,LATENT_BYTES);
        for(unsigned t=0;t<16;t++) {
            float a[4096],b[4096],*in=a,*out=b;unsigned h=16;
            for(unsigned c=0;c<3;c++) {
                unsigned sum=0;
                for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)sum+=rgb[(((t/4*16+y)*64)+t%4*16+x)*3+c];
                uint8_t base=(uint8_t)((sum+128)/256);((uint8_t*)latent)[c*16+t]=base;
                for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)in[c*256+y*16+x]=(rgb[(((t/4*16+y)*64)+t%4*16+x)*3+c]-base)/255.f;
            }
            for(unsigned i=0;i<m->split;i++){h=layer_run(&m->layers[i],in,h,out,m->spatial_kernel,i);float *tmp=in;in=out;out=tmp;}
            for(unsigned c=0;c<12;c++)latent[48+c*16+t]=(int8_t)lrintf(fminf(1,fmaxf(-1,in[c]))*127);
        }
        return;
    }
#ifndef TILE_COMPONENT_PROFILE
    if(m->spatial_kernel==4 && row_eligible(m)){encode_rows(m,rgb,latent);return;}
#else
    /* The diagnostic build requires a full preactivation pass per layer. */
    (void)row_eligible;(void)encode_rows;
#endif
    encode_full(m,rgb,latent);
}
void tile_decode(const struct tile_model *m,const int8_t *latent,uint8_t *rgb) {
    if(m->format==4) {
        for(unsigned t=0;t<16;t++) {
            float a[4096],b[4096],*in=a,*out=b;unsigned h=1;
            for(unsigned c=0;c<12;c++)in[c]=latent[48+c*16+t]/127.f;
            for(unsigned i=m->split;i<m->count;i++){h=layer_run(&m->layers[i],in,h,out,m->spatial_kernel,i);float *tmp=in;in=out;out=tmp;}
            for(unsigned c=0;c<3;c++)for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++) {
                float v=in[c*256+y*16+x]+((const uint8_t*)latent)[c*16+t]/255.f;
                rgb[(((t/4*16+y)*64)+t%4*16+x)*3+c]=(uint8_t)lrintf(fminf(1,fmaxf(0,v))*255);
            }
        }
        return;
    }
    float a[65536],b[65536],*in=a,*out=b;unsigned h=4;
    for(unsigned i=0;i<(m->format==3?208u:256u);i++)in[i]=latent[i+(m->format==3?48:0)]/127.0f;
    for(unsigned i=m->split;i<m->count;i++) {h=layer_run(&m->layers[i],in,h,out,m->spatial_kernel,i);float *tmp=in;in=out;out=tmp;}
    for(unsigned c=0;c<3;c++)for(unsigned j=0;j<4096;j++) {
        float value=in[c*4096+j];
        if(m->format==3)value+=((const uint8_t*)latent)[c*16+(j/64/16)*4+(j%64/16)]/255.0f;
        rgb[j*3+c]=(uint8_t)lrintf(fminf(1,fmaxf(0,value))*255);
    }
}
