#define _GNU_SOURCE
#include "tile_model.h"
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* 480x360 RGB, edge-padded to 8x6 independent 64x64 blocks. No packet I/O. */
static struct tile_model model,reference_model;
static pthread_barrier_t ready,begin,end;
static uint8_t *input,*output,*expected,*image,*canvas;
static unsigned workers,frames,in_bytes,out_bytes,decode,frame_mode,kernel;
static unsigned counts[16];
static uint64_t times[256];
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void pin(unsigned cpu){cpu_set_t s;CPU_ZERO(&s);CPU_SET(cpu,&s);if(pthread_setaffinity_np(pthread_self(),sizeof(s),&s))exit(12);}
static void calculate(const struct tile_model *m,const uint8_t *in,uint8_t *out){if(decode)tile_decode(m,(const int8_t*)in,out);else tile_encode(m,in,(int8_t*)out);}
static void pack(void){
    for(unsigned by=0;by<6;by++)for(unsigned bx=0;bx<8;bx++)for(unsigned y=0;y<64;y++)for(unsigned x=0;x<64;x++){
        unsigned sy=by*64+y,sx=bx*64+x;if(sy>=360)sy=359;if(sx>=480)sx=479;
        memcpy(input+((by*8+bx)*4096+y*64+x)*3,image+(sy*480+sx)*3,3);
    }
}
static void assemble(void){
    for(unsigned y=0;y<360;y++)for(unsigned x=0;x<480;x++)
        memcpy(canvas+(y*480+x)*3,output+(((y/64)*8+x/64)*4096+(y%64)*64+x%64)*3,3);
}
static void *worker(void *arg){
    unsigned id=(unsigned)(uintptr_t)arg;pin(7+id);uint8_t warm[BLOCK_BYTES];
    for(unsigned j=0;j<3;j++)calculate(&model,input+(id%48)*in_bytes,warm);
    pthread_barrier_wait(&ready);
    unsigned loops=frame_mode?frames:1,total=frame_mode?48:48*frames;
    for(unsigned r=0;r<loops;r++){
        pthread_barrier_wait(&begin);
        for(unsigned i=id;i<total;i+=workers){calculate(&model,input+(i%48)*in_bytes,output+(size_t)i*out_bytes);counts[id]++;}
        pthread_barrier_wait(&end);
    }
    return NULL;
}
static int cmp(const void *a,const void *b){uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b;return (x>y)-(x<y);}
int main(int argc,char **argv){
    if(argc!=9)return 2;
    decode=!strcmp(argv[3],"decode");kernel=(unsigned)atoi(argv[4]);workers=(unsigned)atoi(argv[5]);frames=(unsigned)atoi(argv[6]);frame_mode=!strcmp(argv[7],"frames");
    if((strcmp(argv[3],"encode")&&strcmp(argv[3],"decode")) || (strcmp(argv[7],"frames")&&strcmp(argv[7],"throughput")) || (kernel!=3&&kernel!=5&&kernel!=6) || !workers||workers>16||!frames||frames>(frame_mode?256u:1024u))return 2;
    pin(4);
    if(tile_model_load(&model,argv[1])||tile_model_load(&reference_model,argv[1]))return 3;
    model.spatial_kernel=kernel;reference_model.spatial_kernel=3;
    in_bytes=decode?LATENT_BYTES:BLOCK_BYTES;out_bytes=decode?BLOCK_BYTES:LATENT_BYTES;
    unsigned total=frame_mode?48:48*frames;
    input=malloc(48*in_bytes);output=calloc(total,out_bytes);expected=malloc(48*out_bytes);image=malloc(480*360*3);canvas=malloc(480*360*3);
    if(!input||!output||!expected||!image||!canvas)return 4;
    FILE *f=fopen(argv[2],"rb");if(!f||fread(input,in_bytes,48,f)!=48||fgetc(f)!=EOF)return 4;fclose(f);
    f=fopen(argv[8],"rb");if(!f||fread(image,1,480*360*3,f)!=480*360*3||fgetc(f)!=EOF)return 4;fclose(f);
    for(unsigned i=0;i<48;i++)calculate(&reference_model,input+i*in_bytes,expected+i*out_bytes);
    /* Fault pages in before timing. Validation is outside measured regions. */
    memset(canvas,0,480*360*3);memset(output,0,(size_t)total*out_bytes);
    if(pthread_barrier_init(&ready,NULL,workers+1)||pthread_barrier_init(&begin,NULL,workers+1)||pthread_barrier_init(&end,NULL,workers+1))return 5;
    pthread_t threads[16];for(unsigned i=0;i<workers;i++)if(pthread_create(&threads[i],NULL,worker,(void*)(uintptr_t)i))return 5;
    pthread_barrier_wait(&ready);
    unsigned loops=frame_mode?frames:1,mismatches=0;uint64_t elapsed=0;
    for(unsigned r=0;r<loops;r++){
        /* Thread startup, model loading and warmup are outside timing. */
        uint64_t start=ns();
        if(frame_mode&&!decode)pack();
        pthread_barrier_wait(&begin);pthread_barrier_wait(&end);
        if(frame_mode&&decode)assemble();
        times[r]=ns()-start;elapsed+=times[r];
        for(unsigned i=0;i<total;i++)if(memcmp(output+(size_t)i*out_bytes,expected+(i%48)*out_bytes,out_bytes))mismatches++;
    }
    for(unsigned i=0;i<workers;i++)pthread_join(threads[i],NULL);
    qsort(times,loops,sizeof(*times),cmp);
    printf("{\"operation\":\"%s\",\"mode\":\"%s\",\"kernel\":%u,\"workers\":%u,\"frames\":%u,\"blocks\":%u,\"elapsed_ns\":%lu,\"frames_per_second\":%.6f,\"blocks_per_second\":%.6f,",argv[3],argv[7],kernel,workers,frames,48*frames,elapsed,frames*1e9/elapsed,48*frames*1e9/elapsed);
    if(frame_mode)printf("\"p50_frame_ms\":%.6f,\"p99_frame_ms\":%.6f,",times[(loops-1)/2]/1e6,times[(loops-1)*99/100]/1e6);
    else printf("\"p50_frame_ms\":null,\"p99_frame_ms\":null,");
    printf("\"mismatches\":%u,\"worker_blocks\":[",mismatches);
    for(unsigned i=0;i<workers;i++){printf("%s%u",i?",":"",counts[i]);}puts("]}");
    free(input);free(output);free(expected);free(image);free(canvas);return mismatches?6:0;
}

