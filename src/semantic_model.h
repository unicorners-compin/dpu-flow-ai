#ifndef SEMANTIC_MODEL_H
#define SEMANTIC_MODEL_H
#include "tile_model.h"
#define SEMANTIC_MAX_TILES 4096
#define SEMANTIC_FEATURES 101
/* Frame dimensions are padded multiples of64, at most1024, interleaved RGB. */
int semantic_plan(const struct tile_model *,const uint8_t *,unsigned,unsigned,uint8_t *,float *,float *);
unsigned semantic_pack(const int8_t *,const uint8_t *,uint8_t *);
int semantic_unpack(const uint8_t *,unsigned,int8_t *,uint8_t *);
void semantic_decode(const struct tile_model *,const int8_t *,const uint8_t *,uint8_t *);
#endif
