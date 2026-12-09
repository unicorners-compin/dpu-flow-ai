#include "vehicular_frame_codec.h"
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#include <jpeglib.h>
struct errors {struct jpeg_error_mgr pub;jmp_buf jump;};
static void fail(j_common_ptr c){struct errors *e=(struct errors*)c->err;longjmp(e->jump,1);}
int veh_jpeg_encode(const uint8_t *rgb,unsigned q,uint8_t **out,size_t *n){
 struct jpeg_compress_struct c={0};struct errors e;c.err=jpeg_std_error(&e.pub);e.pub.error_exit=fail;
 if(setjmp(e.jump)){jpeg_destroy_compress(&c);return -1;}
 jpeg_create_compress(&c);unsigned long length=0;*out=NULL;jpeg_mem_dest(&c,out,&length);
 c.image_width=c.image_height=256;c.input_components=3;c.in_color_space=JCS_RGB;
 jpeg_set_defaults(&c);jpeg_set_quality(&c,q,TRUE);c.optimize_coding=TRUE;c.dct_method=JDCT_ISLOW;
 jpeg_start_compress(&c,TRUE);
 while(c.next_scanline<256){JSAMPROW row=(JSAMPROW)(rgb+c.next_scanline*768);jpeg_write_scanlines(&c,&row,1);}
 jpeg_finish_compress(&c);jpeg_destroy_compress(&c);*n=length;return 0;
}
int veh_jpeg_decode(const uint8_t *code,size_t n,uint8_t *rgb){
 struct jpeg_decompress_struct c={0};struct errors e;c.err=jpeg_std_error(&e.pub);e.pub.error_exit=fail;
 if(setjmp(e.jump)){jpeg_destroy_decompress(&c);return -1;}
 jpeg_create_decompress(&c);jpeg_mem_src(&c,code,n);jpeg_read_header(&c,TRUE);c.out_color_space=JCS_RGB;
 if(c.image_width!=256||c.image_height!=256){jpeg_destroy_decompress(&c);return -1;}
 jpeg_start_decompress(&c);if(c.output_components!=3){jpeg_destroy_decompress(&c);return -1;}
 while(c.output_scanline<256){JSAMPROW row=rgb+c.output_scanline*768;jpeg_read_scanlines(&c,&row,1);}
 jpeg_finish_decompress(&c);jpeg_destroy_decompress(&c);return 0;
}
