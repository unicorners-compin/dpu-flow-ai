#define _POSIX_C_SOURCE 200809L
#include "semantic_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static int write_file(const char *prefix,const char *suffix,const void *data,size_t bytes) {
    char path[4096];if(snprintf(path,sizeof(path),"%s.%s",prefix,suffix)>=(int)sizeof(path))return -1;
    FILE *f=fopen(path,"wb");if(!f)return -1;int rc=fwrite(data,1,bytes,f)==bytes?0:-1;fclose(f);return rc;
}
int main(int argc,char **argv) {
    if(argc!=6)return 2;
    unsigned w=(unsigned)atoi(argv[2]),h=(unsigned)atoi(argv[3]);
    if(!w || !h || w>1024 || h>1024 || w%64 || h%64)return 2;
    struct tile_model *m=calloc(1,sizeof(*m));if(!m || tile_model_load(m,argv[1]) || m->format!=4)return 3;m->spatial_kernel=3;
    unsigned n=w*h/256;uint8_t *rgb=malloc(w*h*3),*out=malloc(w*h*3),*levels=malloc(n);
    float *features=malloc(n*SEMANTIC_FEATURES*sizeof(float)),*scores=malloc(n*2*sizeof(float));
    if(!rgb || !out || !levels || !features || !scores)return 4;
    FILE *f=fopen(argv[4],"rb");if(!f || fread(rgb,1,w*h*3,f)!=w*h*3 || fgetc(f)!=EOF)return 5;fclose(f);
    uint64_t start=ns();if(semantic_plan(m,rgb,w,h,levels,features,scores))return 6;uint64_t plan=ns()-start,encode=0,decode=0;
    unsigned bytes=0,blocks=0,counts[3]={0};for(unsigned i=0;i<n;i++)counts[levels[i]/6]++;
    for(unsigned by=0;by<h;by+=64)for(unsigned bx=0;bx<w;bx+=64) {
        uint8_t b[BLOCK_BYTES],r[BLOCK_BYTES],q[16],q2[16],wire[256];int8_t z[256],recv[256];
        for(unsigned y=0;y<64;y++)memcpy(b+y*64*3,rgb+((by+y)*w+bx)*3,64*3);
        for(unsigned t=0;t<16;t++)q[t]=levels[(by/16+t/4)*(w/16)+bx/16+t%4];
        start=ns();tile_encode(m,b,z);encode+=ns()-start;
        unsigned size=semantic_pack(z,q,wire);if(!size || semantic_unpack(wire,size,recv,q2) || memcmp(q,q2,16))return 7;
        start=ns();semantic_decode(m,recv,q2,r);decode+=ns()-start;
        for(unsigned y=0;y<64;y++)memcpy(out+((by+y)*w+bx)*3,r+y*64*3,64*3);
        bytes+=size;blocks++;
    }
    if(write_file(argv[5],"rgb",out,w*h*3) || write_file(argv[5],"levels",levels,n) ||
       write_file(argv[5],"features",features,n*SEMANTIC_FEATURES*sizeof(float)) || write_file(argv[5],"gains",scores,n*2*sizeof(float)))return 8;
    printf("{\"model_id\":%u,\"width\":%u,\"height\":%u,\"mode\":%u,\"blocks\":%u,\"payload_bytes\":%u,\"wire_bytes\":%u,\"policy_ns\":%lu,\"encode_ns\":%lu,\"decode_ns\":%lu,\"level_counts\":[%u,%u,%u]}\n",m->id,w,h,m->policy_mode,blocks,bytes,bytes+blocks*114,plan,encode,decode,counts[0],counts[1],counts[2]);
    free(rgb);free(out);free(levels);free(features);free(scores);free(m);return 0;
}
