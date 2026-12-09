#include "tilenic_schedule.h"
#include <stdlib.h>
void *tn_open(unsigned policy,uint32_t seed){struct tn_schedule *s=malloc(sizeof(*s));if(s&&tn_init(s,policy,seed)){free(s);return NULL;}return s;}
void tn_close(void *s){free(s);}
int tn_done(void *s,unsigned t,float f){return tn_complete(s,t,f);}
int tn_next(void *s){return tn_choose(s);}
int tn_sent(void *s,unsigned t){return tn_commit(s,t);}
uint32_t tn_pixels(const uint8_t *p){return tn_pixel(p);}
unsigned tn_at(void *s,unsigned i){return i<256?((struct tn_schedule*)s)->permutation[i]:256;}
