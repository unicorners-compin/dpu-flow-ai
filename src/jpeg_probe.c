/* Independent JPEG streams, shared tables, and native pinned compute probe. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <jpeglib.h>
#define STR1(x) #x
#define STR(x) STR1(x)

struct item { unsigned char *rgb,*code; unsigned long size; };
struct codec { struct jpeg_compress_struct enc; struct jpeg_decompress_struct dec;
    struct jpeg_error_mgr ee,de; };
struct worker { unsigned id,workers,repeats,count,w,h,quality,sub,tiled; int cpu;
    struct item *items; unsigned char *tables; unsigned long table_size;
    pthread_barrier_t *barrier; uint64_t elapsed; unsigned done; int decode; };
static uint64_t now(void) { struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec; }
static void *alloc(size_t n) {void *p=malloc(n);if(!p){perror("malloc");exit(3);}return p;}
static void init(struct codec *c,unsigned w,unsigned h,unsigned q,unsigned sub,int tiled) {
    c->enc.err=jpeg_std_error(&c->ee);jpeg_create_compress(&c->enc);
    c->enc.image_width=w;c->enc.image_height=h;c->enc.input_components=3;c->enc.in_color_space=JCS_RGB;
    jpeg_set_defaults(&c->enc);jpeg_set_quality(&c->enc,(int)q,TRUE);
    c->enc.comp_info[0].h_samp_factor=sub==420?2:1;c->enc.comp_info[0].v_samp_factor=sub==420?2:1;
    c->enc.dct_method=JDCT_ISLOW;c->enc.optimize_coding=!tiled;c->enc.write_JFIF_header=FALSE;
    if(tiled)jpeg_suppress_tables(&c->enc,TRUE);
    c->dec.err=jpeg_std_error(&c->de);jpeg_create_decompress(&c->dec);
}
static void encode(struct codec *c,const unsigned char *rgb,unsigned char **out,unsigned long *size,int tiled) {
    *out=NULL;*size=0;jpeg_mem_dest(&c->enc,out,size);jpeg_start_compress(&c->enc,!tiled);
    while(c->enc.next_scanline<c->enc.image_height) {JSAMPROW row=(JSAMPROW)(rgb+3*c->enc.image_width*c->enc.next_scanline);jpeg_write_scanlines(&c->enc,&row,1);}
    jpeg_finish_compress(&c->enc);
}
static void tables_in(struct codec *c,unsigned char *tables,unsigned long size) {
    if(size){jpeg_mem_src(&c->dec,tables,size);if(jpeg_read_header(&c->dec,FALSE)!=JPEG_HEADER_TABLES_ONLY)exit(4);}
}
static void decode(struct codec *c,unsigned char *in,unsigned long size,unsigned char *rgb,unsigned w,unsigned h) {
    jpeg_mem_src(&c->dec,in,size);jpeg_read_header(&c->dec,TRUE);c->dec.out_color_space=JCS_RGB;c->dec.dct_method=JDCT_ISLOW;
    jpeg_start_decompress(&c->dec);if(c->dec.output_width!=w||c->dec.output_height!=h||c->dec.output_components!=3)exit(4);
    while(c->dec.output_scanline<h){JSAMPROW row=rgb+3*w*c->dec.output_scanline;jpeg_read_scanlines(&c->dec,&row,1);}jpeg_finish_decompress(&c->dec);
}
static void destroy(struct codec *c){jpeg_destroy_compress(&c->enc);jpeg_destroy_decompress(&c->dec);}
static void *run(void *v) {
    struct worker *a=v;
    if(a->cpu>=0){cpu_set_t set;CPU_ZERO(&set);CPU_SET(a->cpu,&set);if(pthread_setaffinity_np(pthread_self(),sizeof(set),&set))exit(5);}
    struct codec c;init(&c,a->w,a->h,a->quality,a->sub,a->tiled);tables_in(&c,a->tables,a->table_size);
    unsigned char *rgb=alloc((size_t)a->w*a->h*3),*out=NULL;unsigned long size=0;
    /* Warm each worker's codec and allocator before the barrier. */
    encode(&c,a->items[a->id%a->count].rgb,&out,&size,a->tiled);free(out);
    decode(&c,a->items[a->id%a->count].code,a->items[a->id%a->count].size,rgb,a->w,a->h);
    pthread_barrier_wait(a->barrier);uint64_t start=now();
    for(unsigned r=0;r<a->repeats;r++)for(unsigned i=a->id;i<a->count;i+=a->workers){
        if(a->decode)decode(&c,a->items[i].code,a->items[i].size,rgb,a->w,a->h);
        else {encode(&c,a->items[i].rgb,&out,&size,a->tiled);free(out);}a->done++;
    }
    a->elapsed=now()-start;free(rgb);destroy(&c);return NULL;
}
static uint64_t bench(struct worker base,int direction,unsigned workers,int cpu) {
    pthread_t threads[16];struct worker args[16];pthread_barrier_t barrier;
    if(pthread_barrier_init(&barrier,NULL,workers))exit(5);
    for(unsigned i=0;i<workers;i++){args[i]=base;args[i].id=i;args[i].workers=workers;args[i].cpu=cpu<0?-1:cpu+(int)i;args[i].decode=direction;args[i].barrier=&barrier;args[i].done=0;
        if(pthread_create(&threads[i],NULL,run,&args[i]))exit(5);}
    uint64_t elapsed=0;unsigned done=0;
    for(unsigned i=0;i<workers;i++){pthread_join(threads[i],NULL);if(!args[i].done)exit(5);done+=args[i].done;if(args[i].elapsed>elapsed)elapsed=args[i].elapsed;}
    pthread_barrier_destroy(&barrier);if(done!=base.count*base.repeats)exit(5);return elapsed;
}
static void write_bytes(FILE *f,const void *p,size_t n){if(n && fwrite(p,1,n,f)!=n)exit(6);}
static void u32(FILE *f,uint32_t n){unsigned char b[4]={n,n>>8,n>>16,n>>24};write_bytes(f,b,4);}
int main(int argc,char **argv) {
    if(argc!=11){fputs("input.rgb width height block(0|64) quality subsampling(420|444) prefix repeats workers first_cpu(-1=unpinned)\n",stderr);return 2;}
    unsigned width=atoi(argv[2]),height=atoi(argv[3]),block=atoi(argv[4]),q=atoi(argv[5]),sub=atoi(argv[6]),repeats=atoi(argv[8]),workers=atoi(argv[9]);int cpu=atoi(argv[10]);
    if(!width||!height||width>4096||height>4096||(block&&block!=64)||!q||q>100||(sub!=420&&sub!=444)||!repeats||repeats>256||!workers||workers>16||cpu < -1||cpu+ (int)workers>CPU_SETSIZE)return 2;
    unsigned w=block?block:width,h=block?block:height,cols=(width+w-1)/w,rows=(height+h-1)/h,count=cols*rows;
    if(workers>count)return 2;
    FILE *f=fopen(argv[1],"rb");size_t bytes=(size_t)width*height*3;unsigned char *input=alloc(bytes),*output=alloc(bytes);
    if(!f||fread(input,1,bytes,f)!=bytes||fgetc(f)!=EOF)return 3;
    fclose(f);
    struct item *items=calloc(count,sizeof(*items));if(!items)return 3;
    struct codec c;init(&c,w,h,q,sub,block!=0);unsigned char *tables=NULL;unsigned long table_size=0;
    if(block){jpeg_suppress_tables(&c.enc,FALSE);jpeg_mem_dest(&c.enc,&tables,&table_size);jpeg_write_tables(&c.enc);}
    tables_in(&c,tables,table_size);unsigned char *decoded=alloc((size_t)w*h*3);uint64_t coded=0;
    for(unsigned i=0;i<count;i++){
        items[i].rgb=alloc((size_t)w*h*3);unsigned x0=(i%cols)*w,y0=(i/cols)*h;
        for(unsigned y=0;y<h;y++)for(unsigned x=0;x<w;x++){unsigned sx=x0+x<width?x0+x:width-1,sy=y0+y<height?y0+y:height-1;memcpy(items[i].rgb+3*(y*w+x),input+3*(sy*width+sx),3);}
        encode(&c,items[i].rgb,&items[i].code,&items[i].size,block!=0);coded+=items[i].size;
        decode(&c,items[i].code,items[i].size,decoded,w,h);
        for(unsigned y=0;y<h&&y0+y<height;y++){unsigned n=x0+w<=width?w:width-x0;memcpy(output+3*((y0+y)*width+x0),decoded+3*y*w,3*n);}
    }
    destroy(&c);free(decoded);char path[1024];
    if(strcmp(argv[7],"-")){
        if(snprintf(path,sizeof(path),"%s.rgb",argv[7])>=(int)sizeof(path))return 2;
        f=fopen(path,"wb");if(!f)return 6;write_bytes(f,output,bytes);if(fclose(f))return 6;
        if(snprintf(path,sizeof(path),"%s.jpc",argv[7])>=(int)sizeof(path))return 2;
        f=fopen(path,"wb");if(!f)return 6;
        write_bytes(f,"TJPEG001",8);u32(f,width);u32(f,height);u32(f,block);u32(f,q);u32(f,sub);u32(f,count);u32(f,table_size);write_bytes(f,tables,table_size);
        for(unsigned i=0;i<count;i++){u32(f,items[i].size);write_bytes(f,items[i].code,items[i].size);}if(fclose(f))return 6;
    }
    struct worker base={.repeats=repeats,.count=count,.w=w,.h=h,.quality=q,.sub=sub,.tiled=block!=0,.items=items,.tables=tables,.table_size=table_size};
    uint64_t enc=bench(base,0,workers,cpu),dec=bench(base,1,workers,cpu);
    printf("{\"library\":\"libjpeg-turbo\",\"version\":\"%s\",\"width\":%u,\"height\":%u,\"block\":%u,\"quality\":%u,\"subsampling\":%u,\"blocks\":%u,\"workers\":%u,\"first_cpu\":%d,\"repeats\":%u,\"codec_bytes\":%llu,\"table_bytes\":%lu,\"encode_ns\":%llu,\"decode_ns\":%llu,\"lengths\":[",STR(LIBJPEG_TURBO_VERSION),width,height,block,q,sub,count,workers,cpu,repeats,(unsigned long long)(coded+table_size),table_size,(unsigned long long)enc,(unsigned long long)dec);
    for(unsigned i=0;i<count;i++){printf("%s%lu",i?",":"",items[i].size);free(items[i].rgb);free(items[i].code);}puts("]}");
    free(items);free(input);free(output);free(tables);return 0;
}
