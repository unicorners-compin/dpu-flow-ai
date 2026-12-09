#define _POSIX_C_SOURCE 200809L
#include "tile_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
int main(int argc,char **argv) {
    if(argc!=6)return 2;
#ifdef TILE_COMPONENT_PROFILE
    if(!strcmp(argv[4],"row")){fputs("row timing requires the integrated benchmark\n",stderr);return 2;}
#endif
    static struct tile_model model;
    if(tile_model_load(&model,argv[1]))return 3;
    if(strcmp(argv[4],"binary-sign") && strcmp(argv[4],"binary") && strcmp(argv[4],"reference") && strcmp(argv[4],"spatial") && strcmp(argv[4],"phase") && strcmp(argv[4],"reuse") && strcmp(argv[4],"row"))return 2;
    model.spatial_kernel=!strcmp(argv[4],"binary-sign")?6:!strcmp(argv[4],"binary")?5:!strcmp(argv[4],"row")?4:!strcmp(argv[4],"reuse")?3:!strcmp(argv[4],"phase")?2:!strcmp(argv[4],"spatial");
    unsigned repeats=(unsigned)strtoul(argv[5],NULL,10);
    if(!repeats || repeats>100)return 2;
    FILE *f=fopen(argv[2],"rb");if(!f)return 4;
    if(fseek(f,0,SEEK_END))return 4;
    long size=ftell(f);rewind(f);
    if(size<=0 || size%BLOCK_BYTES || size>BLOCK_BYTES*1024)return 4;
    uint8_t *input=malloc((size_t)size);if(!input || fread(input,1,(size_t)size,f)!=(size_t)size)return 4;
    fclose(f);
    char path[1024];
    if(snprintf(path,sizeof(path),"%s.rgb",argv[3])>=(int)sizeof(path))return 4;
    FILE *rgbout=fopen(path,"wb");
    if(snprintf(path,sizeof(path),"%s.latent",argv[3])>=(int)sizeof(path))return 4;
    FILE *zout=fopen(path,"wb");if(!rgbout || !zout)return 4;
    uint8_t rgb[BLOCK_BYTES];int8_t z[LATENT_BYTES];
    for(unsigned i=0;i<3;i++){tile_encode(&model,input,z);tile_decode(&model,z,rgb);}
    memset(tile_layer_ns,0,sizeof(tile_layer_ns));memset(tile_layer_calls,0,sizeof(tile_layer_calls));
#ifdef TILE_COMPONENT_PROFILE
    memset(tile_conv_ns,0,sizeof(tile_conv_ns));memset(tile_activation_ns,0,sizeof(tile_activation_ns));
#endif
    uint64_t enc=0,dec=0;unsigned blocks=(unsigned)size/BLOCK_BYTES;
    for(unsigned r=0;r<repeats;r++)for(unsigned i=0;i<blocks;i++) {
        uint64_t t=ns();tile_encode(&model,input+i*BLOCK_BYTES,z);enc+=ns()-t;
        t=ns();tile_decode(&model,z,rgb);dec+=ns()-t;
        if(!r && (fwrite(rgb,1,sizeof(rgb),rgbout)!=sizeof(rgb) || fwrite(z,1,sizeof(z),zout)!=sizeof(z)))return 5;
    }
    if(fclose(rgbout) || fclose(zout))return 5;
    printf("{\"kernel\":\"%s\",\"model_id\":%u,\"blocks\":%u,\"repeats\":%u,\"encode_mean_us\":%.3f,\"decode_mean_us\":%.3f,\"layers\":[",argv[4],model.id,blocks,repeats,enc/1000.0/(blocks*repeats),dec/1000.0/(blocks*repeats));
    for(unsigned i=0;i<model.count;i++) {
        const struct tile_layer *l=&model.layers[i];
        printf("%s{\"index\":%u,\"ci\":%u,\"co\":%u,\"up\":%u,\"stride\":%u,\"mode\":%u,\"mean_us\":%.3f",i?",":"",i,l->ci,l->co,l->up,l->stride,l->mode,tile_layer_ns[i]/1000.0/tile_layer_calls[i]);
#ifdef TILE_COMPONENT_PROFILE
        printf(",\"conv_layout_us\":%.3f,\"activation_us\":%.3f",tile_conv_ns[i]/1000.0/tile_layer_calls[i],tile_activation_ns[i]/1000.0/tile_layer_calls[i]);
#endif
        printf("}");
    }
#ifdef TILE_COMPONENT_PROFILE
    puts("],\"component_profile\":true}");
#else
    puts("],\"component_profile\":false}");
#endif
    free(input);return 0;
}
