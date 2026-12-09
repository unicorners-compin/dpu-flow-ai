#define _POSIX_C_SOURCE 200809L
#include "scorer_compact.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

static volatile double sink;
static uint64_t ns(clockid_t clock) {
    struct timespec t;
    if (clock_gettime(clock,&t)) exit(10);
    return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
}
static void calc(const struct sv1_model *m, const uint8_t *rgb,
                 unsigned i, unsigned kind, float *g) {
    uint8_t base[3];
    if (kind<2) {
        float h[1024];
        if (kind==0) sv1_analyze(m,rgb,base,h);
        else scorer_direct_f32(m,rgb,base,h);
        sv1_local_score(m,h,base,i,g);
    } else if (kind==2) {
        int8_t h[1024];
        scorer_direct_i8(m,rgb,base,h);scorer_head_i8(m,h,base,i,g);
    } else {
        uint64_t h[16];
        scorer_direct_bits(m,rgb,base,h);scorer_head_bits(m,h,base,i,g);
    }
}
static int check(const struct sv1_model *m,const uint8_t *rgb,unsigned i,float *scores) {
    float hf[1024],hd[1024],g[4][2];int8_t hi[1024];uint64_t hb[16];uint8_t b[4][3];
    sv1_analyze(m,rgb,b[0],hf);scorer_direct_f32(m,rgb,b[1],hd);
    scorer_direct_i8(m,rgb,b[2],hi);scorer_direct_bits(m,rgb,b[3],hb);
    if (memcmp(b[0],b[1],3)||memcmp(b[0],b[2],3)||memcmp(b[0],b[3],3)||memcmp(hf,hd,sizeof(hf))) return 1;
    for (unsigned j=0;j<1024;j++)
        if (hf[j]!=(float)hi[j] || hf[j]!=((hb[j/64]>>(j%64))&1 ? 1.f : -1.f)) return 2;
    sv1_local_score(m,hf,b[0],i,g[0]);sv1_local_score(m,hd,b[1],i,g[1]);
    scorer_head_i8(m,hi,b[2],i,g[2]);scorer_head_bits(m,hb,b[3],i,g[3]);
    for (unsigned k=1;k<4;k++) if (memcmp(g[0],g[k],sizeof(g[0]))) return 3;
    if (!isfinite(g[0][0])||!isfinite(g[0][1])) return 4;
    if (scores) memcpy(scores,g,sizeof(g));
    return 0;
}
static void order(const float scores[256][4][2],unsigned kind,unsigned *out) {
    for (unsigned i=0;i<256;i++) out[i]=i;
    for (unsigned i=1;i<256;i++) {
        unsigned key=out[i],j=i;
        while(j && scores[out[j-1]][kind][0]<scores[key][kind][0]) {out[j]=out[j-1];j--;}
        out[j]=key;
    }
}
int main(int argc,char **argv) {
    if (argc!=4) return 2;
    struct sv1_model m;if(sv1_load(&m,argv[1]))return 3;
    FILE *f=fopen(argv[2],"rb");if(!f)return 4;
    if(fseek(f,0,SEEK_END))return 4;
    long bytes=ftell(f);rewind(f);
    if(bytes!=16*256*768)return 4;
    uint8_t *rgb=malloc((size_t)bytes);if(!rgb)return 4;
    if(fread(rgb,1,(size_t)bytes,f)!=(size_t)bytes)return 4;
    fclose(f);FILE *scores_out=fopen(argv[3],"wb");if(!scores_out)return 4;
    for (unsigned image=0;image<16;image++) {
        float scores[256][4][2];unsigned ref[256],test[256];
        for(unsigned i=0;i<256;i++) {
            int err=check(&m,rgb+(image*256+i)*768,i,&scores[i][0][0]);
            if(err){fprintf(stderr,"mismatch image=%u tile=%u kind=%d\n",image,i,err);return 5;}
        }
        order(scores,0,ref);
        for(unsigned k=1;k<4;k++){order(scores,k,test);if(memcmp(ref,test,sizeof(ref)))return 6;}
        if(fwrite(scores,1,sizeof(scores),scores_out)!=sizeof(scores))return 7;
    }
    fclose(scores_out);
    /* Threshold boundaries, alternating pixels, sign-at-zero and +/- channels. */
    const unsigned values[]={0,63,64,65,127,128,129,191,192,193,254,255};
    unsigned edge_checks=0;
    for(unsigned mode=0;mode<3;mode++)for(unsigned pattern=0;pattern<13;pattern++) {
        struct sv1_model edge=m;uint8_t tile[768];
        for(unsigned c=0;c<16;c++) {
            if(mode==1){edge.layer[0].gain[c]=0;edge.layer[0].bias[c]=(c%3)-1.f;}
            if(mode==2)edge.layer[0].gain[c]=-edge.layer[0].gain[c];
        }
        for(unsigned p=0;p<768;p++)tile[p]=pattern<12?values[pattern]:values[p%12];
        if(check(&edge,tile,pattern,NULL))return 8;
        edge_checks++;
    }
    printf("{\"type\":\"correctness\",\"images\":16,\"real_tiles\":4096,\"synthetic_cases\":%u,\"formats\":4,\"score_bitwise_equal\":true,\"activation_exact\":true,\"orders_equal\":true,\"head\":\"unchanged FP32\"}\n",edge_checks);
    const char *names[]={"legacy_fp32","direct_fp32_control","direct_int8","direct_packed_bits"};
    const unsigned sizes[]={4096,4096,1024,128};
    for(unsigned rep=0;rep<3;rep++)for(unsigned pos=0;pos<4;pos++) {
        unsigned kind=(pos+rep)%4;double sum=0;
        uint64_t wall=ns(CLOCK_MONOTONIC),cpu=ns(CLOCK_THREAD_CPUTIME_ID);
        for(unsigned i=0;i<4096;i++){float g[2];calc(&m,rgb+i*768,i%256,kind,g);sum+=g[0];}
        cpu=ns(CLOCK_THREAD_CPUTIME_ID)-cpu;wall=ns(CLOCK_MONOTONIC)-wall;sink=sum;
        printf("{\"type\":\"microcheck\",\"variant\":\"%s\",\"rep\":%u,\"tiles\":4096,\"activation_bytes\":%u,\"wall_ns\":%llu,\"thread_cpu_ns\":%llu,\"checksum\":%.17g}\n",names[kind],rep,sizes[kind],(unsigned long long)wall,(unsigned long long)cpu,sum);
    }
    sv1_free(&m);free(rgb);return 0;
}
