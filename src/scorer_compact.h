#ifndef SCORER_COMPACT_H
#define SCORER_COMPACT_H
#include "sv1_model.h"

/* Experimental scorer only: no codec ABI or live DPDK default is changed. */
void scorer_direct_f32(const struct sv1_model *, const uint8_t *, uint8_t *, float *);
void scorer_direct_i8(const struct sv1_model *, const uint8_t *, uint8_t *, int8_t *);
void scorer_direct_bits(const struct sv1_model *, const uint8_t *, uint8_t *, uint64_t *);
void scorer_head_i8(const struct sv1_model *, const int8_t *, const uint8_t *, unsigned, float *);
void scorer_head_bits(const struct sv1_model *, const uint64_t *, const uint8_t *, unsigned, float *);
#endif
