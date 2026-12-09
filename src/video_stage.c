#define _GNU_SOURCE
#include "tile_model.h"
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define W 480
#define H 360
#define N 48
#define FB (W*H*3)
/* Exploratory stateful codec. The first frame refreshes all blocks; subsequent
 * frames refresh the largest source-domain changes, plus one oldest block.
 * Encoder and decoder retain the last transmitted state, never the last input.
 * TV01 stores little-endian headers followed by (block index, 256 latent bytes).
 * File I/O is excluded from compute timings. Network pacing is a separate stage.
 */
static struct tile_model model;
static pthread_barrier_t begin,end;
static unsigned workers,decode,stop,jobs,ids[N],counts[16],cpu_base;
static uint8_t blocks[N][BLOCK_BYTES],previous[N][BLOCK_BYTES],latent[N][LATENT_BYTES],canvas[FB];
static uint64_t stamp[N],enc_ns[2400];
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void pin(unsigned cpu){cpu_set_t s;CPU_ZERO(&s);CPU_SET(cpu,&s);if(pthread_setaffinity_np(pthread_self(),sizeof(s),&s)){fputs("affinity failed\n",stderr);exit(12);}}
static void *worker(void *arg){
    unsigned id=(unsigned)(uintptr_t)arg;if(cpu_base!=999)pin(cpu_base+id);
    for(;;){pthread_barrier_wait(&begin);if(stop)break;
        for(unsigned j=id;j<jobs;j+=workers){unsigned i=ids[j];
            if(decode)tile_decode(&model,(int8_t*)latent[i],blocks[i]);
            else tile_encode(&model,blocks[i],(int8_t*)latent[i]);
            counts[id]++;
        }pthread_barrier_wait(&end);
    }return NULL;
}
static void u16(FILE *f,unsigned v){fputc(v&255,f);fputc((v>>8)&255,f);}
static void u32(FILE *f,unsigned v){u16(f,v&65535);u16(f,v>>16);}
static unsigned r16(FILE *f){int a=fgetc(f),b=fgetc(f);if(a<0||b<0)exit(4);return (unsigned)a|((unsigned)b<<8);}
static unsigned r32(FILE *f){unsigned a=r16(f);return a|(r16(f)<<16);}
static void pack(const uint8_t *im){
    for(unsigned i=0;i<N;i++)for(unsigned y=0;y<64;y++){
        unsigned sy=(i/8)*64+y,sx=(i%8)*64;if(sy>=H)sy=H-1;
        unsigned n=sx+64>W?W-sx:64;memcpy(blocks[i]+y*192,im+(sy*W+sx)*3,n*3);
        for(unsigned x=n;x<64;x++)memcpy(blocks[i]+y*192+x*3,im+(sy*W+W-1)*3,3);
    }
}
static void select_blocks(unsigned frame,unsigned k){
    jobs=frame?k:N;if(jobs==N){for(unsigned i=0;i<N;i++)ids[i]=i;return;}
    uint64_t score[N];unsigned chosen[N]={0},oldest=0;
    for(unsigned i=0;i<N;i++){
        if(stamp[i]<stamp[oldest])oldest=i;
        uint64_t s=0;unsigned bx=(i%8)*64,by=(i/8)*64;
        for(unsigned y=0;y<64&&by+y<H;y++)for(unsigned x=0;x<64&&bx+x<W;x++)for(unsigned c=0;c<3;c++){
            unsigned p=y*192+x*3+c;int d=(int)blocks[i][p]-previous[i][p];s+=(unsigned)(d*d);
        }score[i]=s;
    }
    /* One mandatory refresh bounds stale state to <=48 frames, even at rest. */
    ids[0]=oldest;chosen[oldest]=1;
    for(unsigned j=1;j<jobs;j++){unsigned best=N;for(unsigned i=0;i<N;i++)if(!chosen[i]&&(best==N||score[i]>score[best]))best=i;ids[j]=best;chosen[best]=1;}
}
static void assemble(void){
    for(unsigned y=0;y<H;y++)for(unsigned bx=0;bx<8;bx++){
        unsigned x=bx*64,n=x+64>W?W-x:64;
        memcpy(canvas+(y*W+x)*3,blocks[(y/64)*8+bx]+(y%64)*192,n*3);
    }
}
static int cmp(const void *a,const void *b){uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b;return (x>y)-(x<y);}
int main(int argc,char **argv){
    if(argc!=10){fputs("model input output encode|decode kernel workers cpu_base max_blocks frames\n",stderr);return 2;}
    decode=!strcmp(argv[4],"decode");unsigned kernel=(unsigned)atoi(argv[5]);workers=(unsigned)atoi(argv[6]);cpu_base=(unsigned)atoi(argv[7]);unsigned k=(unsigned)atoi(argv[8]),frames=(unsigned)atoi(argv[9]);
    if((!decode&&strcmp(argv[4],"encode"))||!workers||workers>16||!k||k>N||frames<2||frames>2400||kernel>6)return 2;
    if(tile_model_load(&model,argv[1]))return 3;
    model.spatial_kernel=kernel;
    FILE *in=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");if(!in||!out)return 4;
    uint8_t *images=NULL;if(!decode){images=malloc((size_t)frames*FB);if(!images||fread(images,FB,frames,in)!=frames||fgetc(in)!=EOF)return 4;fwrite("TV01",1,4,out);u16(out,W);u16(out,H);u16(out,24);u16(out,frames);u32(out,model.id);}
    else{char magic[4];if(fread(magic,1,4,in)!=4||memcmp(magic,"TV01",4)||r16(in)!=W||r16(in)!=H||r16(in)!=24||r16(in)!=frames||r32(in)!=model.id)return 4;}
    pthread_barrier_init(&begin,NULL,workers+1);pthread_barrier_init(&end,NULL,workers+1);pthread_t thread[16];
    for(unsigned i=0;i<workers;i++)if(pthread_create(&thread[i],NULL,worker,(void*)(uintptr_t)i))return 5;
    /* Warm-up is outside timing and is overwritten before the first frame. */
    jobs=N;for(unsigned i=0;i<N;i++)ids[i]=i;pthread_barrier_wait(&begin);pthread_barrier_wait(&end);memset(counts,0,sizeof(counts));
    uint64_t total=0,blocks_total=0;unsigned max_age=0;
    for(unsigned f=0;f<frames;f++){
        if(decode){if(r32(in)!=f)return 4;jobs=r16(in);if(!jobs||jobs>N||r16(in)!=0||(f==0&&jobs!=N))return 4;unsigned seen[N]={0};for(unsigned j=0;j<jobs;j++){int id=fgetc(in);if(id<0||id>=N||seen[id]++)return 4;ids[j]=(unsigned)id;if(fread(latent[id],1,LATENT_BYTES,in)!=LATENT_BYTES)return 4;}}
        uint64_t t=ns();
        if(!decode){pack(images+(size_t)f*FB);select_blocks(f,k);}
        pthread_barrier_wait(&begin);pthread_barrier_wait(&end);
        if(decode)assemble();else for(unsigned j=0;j<jobs;j++)memcpy(previous[ids[j]],blocks[ids[j]],BLOCK_BYTES);
        enc_ns[f]=ns()-t;total+=enc_ns[f];blocks_total+=jobs;
        for(unsigned j=0;j<jobs;j++)stamp[ids[j]]=f;
        for(unsigned i=0;i<N;i++)if(f-stamp[i]>max_age)max_age=f-stamp[i];
        if(decode){if(fwrite(canvas,1,FB,out)!=FB)return 4;}
        else{u32(out,f);u16(out,jobs);u16(out,0);for(unsigned j=0;j<jobs;j++){unsigned i=ids[j];fputc((int)i,out);if(fwrite(latent[i],1,LATENT_BYTES,out)!=LATENT_BYTES)return 4;}}
    }
    if(decode&&fgetc(in)!=EOF)return 4;
    stop=1;pthread_barrier_wait(&begin);for(unsigned i=0;i<workers;i++)pthread_join(thread[i],NULL);
    if(fclose(out))return 4;
    fclose(in);free(images);uint64_t first=enc_ns[0];qsort(enc_ns+1,frames-1,sizeof(*enc_ns),cmp);
    printf("{\"operation\":\"%s\",\"kernel\":%u,\"workers\":%u,\"cpu_base\":%u,\"frames\":%u,\"blocks\":%lu,\"max_stale_frames\":%u,\"compute_ms\":%.6f,\"fps_compute\":%.6f,\"first_ms\":%.6f,\"steady_p50_ms\":%.6f,\"steady_p99_ms\":%.6f,\"steady_max_ms\":%.6f,\"worker_blocks\":[",argv[4],kernel,workers,cpu_base,frames,blocks_total,max_age,total/1e6,frames*1e9/total,first/1e6,enc_ns[1+(frames-2)/2]/1e6,enc_ns[1+(frames-2)*99/100]/1e6,enc_ns[frames-1]/1e6);
    for(unsigned i=0;i<workers;i++)printf("%s%u",i?",":"",counts[i]);
    puts("]}");return 0;
}
