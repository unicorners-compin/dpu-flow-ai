/* Isolated native mapping experiment. No DPDK or network I/O. */
#define _GNU_SOURCE
#include "tile_model.c"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

struct item {float a[65536],b[65536];float *in,*out;unsigned h;uint8_t base[48];};
struct slot {_Alignas(128) _Atomic unsigned ready;uint64_t stamp;};
struct worker_stat {_Alignas(128) uint64_t start,end,first,second,wait;unsigned count;};
static struct tile_model model;
static struct item *items;
static struct slot slots[32];
static struct worker_stat stats[16];
static uint8_t *input,*output,*expected;
static uint64_t *residence;
static unsigned blocks,total,cut,first_layer,last_layer,input_bytes,output_bytes,workers,cpu_base;
static int pipeline,decode;
static pthread_barrier_t barrier;
static uint64_t timer(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void pin(unsigned cpu){cpu_set_t set;CPU_ZERO(&set);CPU_SET(cpu,&set);if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set))exit(6);}
static void pause_core(void){
#ifdef __aarch64__
    __asm__ volatile("yield");
#else
    __asm__ volatile("pause");
#endif
}
static void begin(struct item *j,const uint8_t *rgb) {
    j->in=j->a;j->out=j->b;j->h=64;
    if(decode) {
        j->h=4;
        if(model.format==3)memcpy(j->base,rgb,48);
        for(unsigned k=0;k<(model.format==3?208u:256u);k++)
            j->in[k]=((const int8_t*)rgb)[k+(model.format==3?48:0)]/127.0f;
        return;
    }
    for(unsigned c=0;c<3;c++)for(unsigned k=0;k<4096;k++)j->in[c*4096+k]=rgb[k*3+c]/255.0f;
    if(model.format==3)for(unsigned c=0;c<3;c++)for(unsigned by=0;by<4;by++)for(unsigned bx=0;bx<4;bx++) {
        unsigned sum=0;
        for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)sum+=rgb[((by*16+y)*64+bx*16+x)*3+c];
        unsigned value=(sum+128)/256;j->base[c*16+by*4+bx]=(uint8_t)value;
        for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)j->in[c*4096+(by*16+y)*64+bx*16+x]-=value/255.0f;
    }
}
static void layers(struct item *j,unsigned first,unsigned last) {
    for(unsigned i=first;i<last;i++) {
        const struct tile_layer *l=&model.layers[i];
        if(!decode && model.spatial_kernel>=6 && !l->mode && l->act==2 && i+1<model.split && model.layers[i+1].mode==2) {
            struct tile_layer sign_input=*l;sign_input.act=0;
            j->h=layer_run(&sign_input,j->in,j->h,j->out,model.spatial_kernel,i);
        } else j->h=layer_run(l,j->in,j->h,j->out,model.spatial_kernel,i);
        float *tmp=j->in;j->in=j->out;j->out=tmp;
    }
}
static void finish(struct item *j,uint8_t *z) {
    if(decode) {
        for(unsigned c=0;c<3;c++)for(unsigned k=0;k<4096;k++) {
            float value=j->in[c*4096+k];
            if(model.format==3)value+=j->base[c*16+(k/64/16)*4+(k%64/16)]/255.0f;
            z[k*3+c]=(uint8_t)lrintf(fminf(1,fmaxf(0,value))*255);
        }
        return;
    }
    if(model.format==3)memcpy(z,j->base,48);
    for(unsigned k=0;k<(model.format==3?208u:256u);k++)
        ((int8_t*)z)[k+(model.format==3?48:0)]=(int8_t)lrintf(fminf(1,fmaxf(-1,j->in[k]))*127);
}

static void calculate(const uint8_t *in,uint8_t *out) {
    if(decode)tile_decode(&model,(const int8_t*)in,out);else tile_encode(&model,in,(int8_t*)out);
}
static void *worker(void *arg) {
    unsigned id=(unsigned)(uintptr_t)arg;struct worker_stat *s=&stats[id];
    pin(cpu_base+id);
    uint8_t warm[BLOCK_BYTES];
    for(unsigned i=0;i<3;i++)calculate(input+(id%blocks)*input_bytes,warm);
    pthread_barrier_wait(&barrier);s->start=timer();
    if(!pipeline) {
        struct item *j=&items[id];
        for(unsigned i=id;i<total;i+=workers) {
            uint64_t t=timer();begin(j,input+(i%blocks)*input_bytes);layers(j,first_layer,cut);
            uint64_t mid=timer();layers(j,cut,last_layer);finish(j,output+(size_t)i*output_bytes);
            uint64_t end=timer();s->first+=mid-t;s->second+=end-mid;s->count++;residence[i]=end-t;
        }
    } else {
        unsigned pair=id/2,stage=id%2,pairs=workers/2,seq=0;
        for(unsigned i=pair;i<total;i+=pairs,seq++) {
            unsigned index=pair*4+seq%4;struct item *j=&items[index];struct slot *slot=&slots[index];
            uint64_t wait=timer();
            while(atomic_load_explicit(&slot->ready,memory_order_acquire)!=stage)pause_core();
            uint64_t t=timer();s->wait+=t-wait;
            if(!stage) {
                slot->stamp=t;begin(j,input+(i%blocks)*input_bytes);layers(j,first_layer,cut);s->first+=timer()-t;
            } else {
                layers(j,cut,last_layer);finish(j,output+(size_t)i*output_bytes);
                uint64_t end=timer();s->second+=end-t;residence[i]=end-slot->stamp;
            }
            s->count++;atomic_store_explicit(&slot->ready,1-stage,memory_order_release);
        }
    }
    s->end=timer();return NULL;
}
static int cmp(const void *a,const void *b){uint64_t x=*(const uint64_t*)a,y=*(const uint64_t*)b;return (x>y)-(x<y);}
int main(int argc,char **argv) {
    /* model corpus.rgb direction mapping cut workers repeats cpu-base coordinator dump-prefix */
    if(argc!=11 || tile_model_load(&model,argv[1]))return 2;
    if(strcmp(argv[3],"encode") && strcmp(argv[3],"decode"))return 2;
    if(strcmp(argv[4],"replica") && strcmp(argv[4],"pipeline"))return 2;
    decode=!strcmp(argv[3],"decode");pipeline=!strcmp(argv[4],"pipeline");
    first_layer=decode?model.split:0;last_layer=decode?model.count:model.split;model.spatial_kernel=6;
    unsigned relative_cut=(unsigned)atoi(argv[5]);workers=(unsigned)atoi(argv[6]);unsigned repeats=(unsigned)atoi(argv[7]);cpu_base=(unsigned)atoi(argv[8]);unsigned coordinator=(unsigned)atoi(argv[9]);
    if(!relative_cut || relative_cut>=last_layer-first_layer || !workers || workers>16 || (pipeline && workers%2) || !repeats || repeats>64 || cpu_base+workers>CPU_SETSIZE || coordinator>=CPU_SETSIZE)return 2;
    cut=first_layer+relative_cut;pin(coordinator);
    FILE *f=fopen(argv[2],"rb");if(!f || fseek(f,0,SEEK_END))return 3;
    long bytes=ftell(f);rewind(f);if(bytes<=0 || bytes%BLOCK_BYTES || bytes>BLOCK_BYTES*1024)return 3;
    blocks=(unsigned)bytes/BLOCK_BYTES;total=blocks*repeats;
    input_bytes=decode?LATENT_BYTES:BLOCK_BYTES;output_bytes=decode?BLOCK_BYTES:LATENT_BYTES;
    uint8_t *rgb=malloc((size_t)bytes);input=malloc((size_t)blocks*input_bytes);output=calloc(total,output_bytes);expected=malloc((size_t)blocks*output_bytes);
    unsigned item_count=pipeline?workers*2:workers;
    items=calloc(item_count,sizeof(*items));residence=calloc(total,sizeof(*residence));
    if(!rgb||!input||!output||!expected||!items||!residence||fread(rgb,1,(size_t)bytes,f)!=(size_t)bytes)return 3;
    fclose(f);
    if(decode)for(unsigned i=0;i<blocks;i++)tile_encode(&model,rgb+(size_t)i*BLOCK_BYTES,(int8_t*)input+(size_t)i*LATENT_BYTES);
    else memcpy(input,rgb,(size_t)bytes);
    for(unsigned i=0;i<blocks;i++)calculate(input+(size_t)i*input_bytes,expected+(size_t)i*output_bytes);
    memset(output,0,(size_t)total*output_bytes);
    /* Fault in private/shared arenas before measuring the mappings. */
    for(size_t i=0;i<item_count*sizeof(*items);i+=4096)((volatile unsigned char*)items)[i]=0;
    for(size_t i=0;i<(size_t)total*output_bytes;i+=4096)((volatile unsigned char*)output)[i]=0;
    if(pthread_barrier_init(&barrier,NULL,workers+1))return 4;
    pthread_t threads[16];for(unsigned id=0;id<workers;id++)if(pthread_create(&threads[id],NULL,worker,(void*)(uintptr_t)id))return 4;
    pthread_barrier_wait(&barrier);
    for(unsigned id=0;id<workers;id++)pthread_join(threads[id],NULL);
    uint64_t start=UINT64_MAX,end=0,first=0,second=0,wait=0;unsigned active=0,mismatches=0;
    for(unsigned id=0;id<workers;id++) {
        if(stats[id].start<start)start=stats[id].start;
        if(stats[id].end>end)end=stats[id].end;
        first+=stats[id].first;second+=stats[id].second;wait+=stats[id].wait;if(stats[id].count)active++;
    }
    for(unsigned i=0;i<total;i++)if(memcmp(expected+(size_t)(i%blocks)*output_bytes,output+(size_t)i*output_bytes,output_bytes))mismatches++;
    if(strcmp(argv[10],"-")) {
        char path[1024];if(snprintf(path,sizeof(path),"%s.%s",argv[10],decode?"rgb":"latent")>=(int)sizeof(path))return 3;
        f=fopen(path,"wb");if(!f || fwrite(output,output_bytes,blocks,f)!=blocks || fclose(f))return 3;
    }
    unsigned h=decode?4:64;for(unsigned i=first_layer;i<cut;i++)h=(h*model.layers[i].up-1)/model.layers[i].stride+1;
    unsigned boundary=h*h*model.layers[cut-1].co*sizeof(float);
    qsort(residence,total,sizeof(*residence),cmp);
    printf("{\"operation\":\"%s\",\"mapping\":\"%s\",\"cut\":%u,\"kernel\":6,\"model_id\":%u,\"workers\":%u,\"active_workers\":%u,\"unique_blocks\":%u,\"total_blocks\":%u,\"elapsed_ns\":%lu,\"blocks_per_s\":%.6f,\"image_equivalent_fps\":%.6f,\"first_stage_us\":%.6f,\"second_stage_us\":%.6f,\"wait_us_per_block\":%.6f,\"p50_residence_us\":%.6f,\"p99_residence_us\":%.6f,\"boundary_bytes\":%u,\"slot_storage_bytes\":%zu,\"mismatched_blocks\":%u,\"worker_counts\":[",argv[3],argv[4],relative_cut,model.id,workers,active,blocks,total,end-start,total*1e9/(end-start),total*1e9/(end-start)/256,first/1000.0/total,second/1000.0/total,wait/1000.0/total,residence[(total-1)/2]/1000.0,residence[(total-1)*99/100]/1000.0,boundary,item_count*sizeof(*items),mismatches);
    for(unsigned id=0;id<workers;id++)printf("%s%u",id?",":"",stats[id].count);
    puts("]}");
    pthread_barrier_destroy(&barrier);free(rgb);free(input);free(output);free(expected);free(items);free(residence);
    return mismatches || active!=workers ? 5:0;
}
