#ifndef SCORER_FAMILY_H
#define SCORER_FAMILY_H
#include <stdint.h>
struct family_layer {int ci,co,k,stride,groups,quant;float input_scale;float *w,*b,*scale;int8_t *qw;};
struct family_model {int kind,n;struct family_layer layers[4];uint64_t bw[16][2];float gain[16],bias[16];};
int family_load(struct family_model *,const char *);
void family_free(struct family_model *);
float family_score(const struct family_model *,const uint8_t *,unsigned);
#endif
