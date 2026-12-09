#define _POSIX_C_SOURCE 200809L
#include "tile_model.h"
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
int main(int argc,char **argv) {
    if(argc!=4)return 2;
    struct tile_model model;if(tile_model_load(&model,argv[1]))return 3;
    FILE *f=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");if(!f||!out)return 4;
    uint8_t rgb[BLOCK_BYTES],decoded[BLOCK_BYTES];int8_t z[LATENT_BYTES];unsigned n=0;
    uint64_t enc=0,dec=0;
    while(fread(rgb,1,BLOCK_BYTES,f)==BLOCK_BYTES) {
        uint64_t t=ns();tile_encode(&model,rgb,z);enc+=ns()-t;
        t=ns();tile_decode(&model,z,decoded);dec+=ns()-t;
        if(fwrite(decoded,1,BLOCK_BYTES,out)!=BLOCK_BYTES)return 5;
        n++;
    }
    fclose(f);fclose(out);
    printf("{\"tiles\":%u,\"model_id\":%u,\"encode_mean_us\":%.3f,\"decode_mean_us\":%.3f}\n",n,model.id,n?enc/1000.0/n:0,n?dec/1000.0/n:0);
    return n?0:6;
}
