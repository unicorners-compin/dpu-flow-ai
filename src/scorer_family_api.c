#include "scorer_family.h"
#include <stdlib.h>
void *family_open(const char *p){struct family_model *m=malloc(sizeof(*m));if(!m)return NULL;if(family_load(m,p)){free(m);return NULL;}return m;}
void family_close(void *p){family_free(p);free(p);}
void family_batch(void *p,const uint8_t *rgb,const unsigned *ids,float *out,unsigned n){for(unsigned i=0;i<n;i++)out[i]=family_score(p,rgb+(size_t)i*768,ids[i]);}
