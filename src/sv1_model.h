#ifndef SV1_MODEL_H
#define SV1_MODEL_H
#include <stdint.h>
struct sv1_layer { unsigned ci,co,k,stride,up,binary,act;float gain[32],bias[32],*w;uint64_t bits[32][5]; };
struct sv1_model { struct sv1_layer layer[11];float local[1378],global[4450],scale;uint64_t id; };
int sv1_load(struct sv1_model *,const char *);
void sv1_free(struct sv1_model *);
void sv1_analyze(const struct sv1_model *,const uint8_t *,uint8_t *,float *);
unsigned sv1_encode(const struct sv1_model *,const uint8_t *,unsigned,uint8_t *);
unsigned sv1_encode_finish(const struct sv1_model *,const uint8_t *,const float *,unsigned,uint8_t *);
int sv1_decode_first(const struct sv1_model *,const uint8_t *,unsigned,unsigned,float *,uint8_t *);
void sv1_decode_last(const struct sv1_model *,const float *,const uint8_t *,uint8_t *);
int sv1_decode(const struct sv1_model *,const uint8_t *,unsigned,unsigned,uint8_t *);
int sv1_plan(const struct sv1_model *,const uint8_t *,unsigned,unsigned,uint8_t *,float *,float *);
void sv1_allocate(const float *,const unsigned *,uint8_t *);
void sv1_local_score(const struct sv1_model *,const float *,const uint8_t *,unsigned,float *);
struct sv1_online {float *v;uint64_t id;};
int sv1_online_load(struct sv1_online *,const char *);
int sv1_online_choose(const struct sv1_online *,unsigned,unsigned,unsigned,const float *);
#endif
