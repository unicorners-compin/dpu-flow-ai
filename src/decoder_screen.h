#ifndef DECODER_SCREEN_H
#define DECODER_SCREEN_H
#include <stdint.h>
struct ds_model {
    unsigned original,binary,low;
    float ds[48],dsb[16],dw[48],dwb[16],mid[2304],midb[16];
    float tail[432],tailb[3],threshold[16],scale[16];
    uint64_t bits[16][3];
};
int ds_load(struct ds_model *, const char *);
void ds_first(const struct ds_model *, const uint8_t *, unsigned, float *);
void ds_last(const struct ds_model *, const uint8_t *, unsigned, const float *, uint8_t *);
#endif
