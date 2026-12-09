/* Standalone native scheduling experiment. Include the model implementation so
 * every arm uses the identical internal layer kernels without public API churn.
 * Do not compile TILE_PROFILE: its global counters are not thread-safe. */
#define _GNU_SOURCE
#include "tile_model.c"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>

struct item {float a[65536],b[65536];float *in,*out;unsigned h;uint8_t base[48];};
struct flag {_Alignas(128) _Atomic unsigned ready;};
struct stat {_Alignas(128) uint64_t first,second,wait,latency_sum,latency_max;unsigned count;};
static struct tile_model model;
static struct item *items;
static struct flag flags[4];
static struct stat stats[2];
static uint8_t *input,*output;
static uint64_t stamps[4];
static unsigned blocks,total,cut,first_layer,last_layer,input_bytes,output_bytes;
static int mode,cpus[2],decode;
static pthread_barrier_t barrier;
static uint64_t timer(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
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
        j->h=layer_run(&model.layers[i],j->in,j->h,j->out,3,i);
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
static void *worker(void *arg) {
    unsigned id=(unsigned)(uintptr_t)arg;struct stat *s=&stats[id];
    cpu_set_t set;CPU_ZERO(&set);CPU_SET(cpus[id],&set);
    if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set))exit(6);
    uint8_t warm[BLOCK_BYTES];struct item *w=&items[id];
    for(unsigned i=0;i<3;i++){begin(w,input);layers(w,first_layer,last_layer);finish(w,warm);}
    pthread_barrier_wait(&barrier);
    if(mode!=2) {
        if(mode==0 && id)return NULL;
        for(unsigned i=id;i<total;i+=(mode==0?1:2)) {
            uint64_t t=timer();begin(w,input+(i%blocks)*input_bytes);layers(w,first_layer,cut);
            uint64_t mid=timer();layers(w,cut,last_layer);finish(w,output+i*output_bytes);
            uint64_t end=timer();s->first+=mid-t;s->second+=end-mid;s->count++;
            s->latency_sum+=end-t;if(end-t>s->latency_max)s->latency_max=end-t;
        }
    } else for(unsigned i=0;i<total;i++) {
        unsigned slot=i%4;struct item *j=&items[slot];uint64_t wait=timer();
        while(atomic_load_explicit(&flags[slot].ready,memory_order_acquire)!=id)pause_core();
        uint64_t t=timer();s->wait+=t-wait;
        if(!id) {
            stamps[slot]=t;begin(j,input+(i%blocks)*input_bytes);layers(j,first_layer,cut);
            s->first+=timer()-t;
        } else {
            layers(j,cut,last_layer);finish(j,output+i*output_bytes);
            uint64_t end=timer();s->second+=end-t;s->latency_sum+=end-stamps[slot];
            if(end-stamps[slot]>s->latency_max)s->latency_max=end-stamps[slot];
        }
        s->count++;atomic_store_explicit(&flags[slot].ready,1-id,memory_order_release);
    }
    return NULL;
}
int main(int argc,char **argv) {
    if((argc!=9 && argc!=10) || tile_model_load(&model,argv[1]))return 2;
    if(argc==10 && strcmp(argv[9],"encode") && strcmp(argv[9],"decode"))return 2;
    decode=argc==10 && !strcmp(argv[9],"decode");
    first_layer=decode?model.split:0;last_layer=decode?model.count:model.split;
    input_bytes=decode?LATENT_BYTES:BLOCK_BYTES;output_bytes=decode?BLOCK_BYTES:LATENT_BYTES;
    model.spatial_kernel=3;
    mode=!strcmp(argv[4],"serial")?0:!strcmp(argv[4],"replica")?1:!strcmp(argv[4],"pipeline")?2:-1;
    cut=(unsigned)atoi(argv[5]);unsigned repeats=(unsigned)atoi(argv[6]);cpus[0]=atoi(argv[7]);cpus[1]=atoi(argv[8]);
    if(mode<0 || !cut || cut>=last_layer-first_layer || !repeats || repeats>10 || cpus[0]<0 || cpus[1]<0 || cpus[0]>=CPU_SETSIZE || cpus[1]>=CPU_SETSIZE || cpus[0]==cpus[1])return 2;
    cut+=first_layer;
    FILE *f=fopen(argv[2],"rb");if(!f || fseek(f,0,SEEK_END))return 3;
    long bytes=ftell(f);rewind(f);if(bytes<=0 || bytes%input_bytes || bytes>input_bytes*1024)return 3;
    blocks=(unsigned)bytes/input_bytes;total=blocks*repeats;
    input=malloc((size_t)bytes);output=malloc(total*output_bytes);items=calloc(4,sizeof(*items));
    if(!input || !output || !items || fread(input,1,(size_t)bytes,f)!=(size_t)bytes)return 3;
    fclose(f);pthread_t threads[2];if(pthread_barrier_init(&barrier,NULL,3))return 4;
    for(unsigned id=0;id<2;id++)if(pthread_create(&threads[id],NULL,worker,(void*)(uintptr_t)id))return 4;
    uint64_t start=timer();pthread_barrier_wait(&barrier);start=timer();
    for(unsigned id=0;id<2;id++)pthread_join(threads[id],NULL);
    uint64_t elapsed=timer()-start;
    for(unsigned i=0;i<total;i++) {
        uint8_t expected[BLOCK_BYTES];
        if(decode)tile_decode(&model,(const int8_t*)input+(i%blocks)*input_bytes,expected);
        else tile_encode(&model,input+(i%blocks)*input_bytes,(int8_t*)expected);
        if(memcmp(expected,output+i*output_bytes,output_bytes))return 5;
    }
    f=fopen(argv[3],"wb");if(!f || fwrite(output,output_bytes,total,f)!=total || fclose(f))return 3;
    double first=(stats[0].first+stats[1].first)/1000.0/total,second=(stats[0].second+stats[1].second)/1000.0/total;
    uint64_t max=stats[0].latency_max>stats[1].latency_max?stats[0].latency_max:stats[1].latency_max;
    printf("{\"direction\":\"%s\",\"mode\":\"%s\",\"cut\":%u,\"blocks\":%u,\"repeats\":%u,\"cpus\":[%d,%d],\"elapsed_s\":%.9f,\"blocks_per_s\":%.3f,\"first_stage_us\":%.3f,\"second_stage_us\":%.3f,\"wait_us_per_block\":%.3f,\"mean_resident_us\":%.3f,\"max_resident_us\":%.3f,\"payload_equal\":true}\n",decode?"decode":"encode",argv[4],cut-first_layer,blocks,repeats,cpus[0],cpus[1],elapsed/1e9,total*1e9/elapsed,first,second,(stats[0].wait+stats[1].wait)/1000.0/total,(stats[0].latency_sum+stats[1].latency_sum)/1000.0/total,max/1000.0);
    pthread_barrier_destroy(&barrier);free(items);free(input);free(output);return 0;
}
