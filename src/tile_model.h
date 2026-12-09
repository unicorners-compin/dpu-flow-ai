#ifndef TILE_MODEL_H
#define TILE_MODEL_H
#include <stdint.h>
#define TILE_BYTES 768
#define BLOCK_SIDE 64
#define BLOCK_BYTES (BLOCK_SIDE*BLOCK_SIDE*3)
#define LATENT_BYTES 256
struct tile_layer {
    uint32_t ci, co, k, stride, groups, up, act, mode, signed_input;
    float scale, bias[16], weights[2304];
    int16_t quant[2304];
    uint64_t bits[16][3];
    /* Runtime-only spatial-major binary weights and exact activation table. */
    uint64_t packed_bits[16][3];
    float binary_values[16][289];
};
struct tile_model {
    uint32_t count, split, id, format;
    unsigned policy_mode;
    float policy_weights[3330]; /* 101->32 tanh->2, W1,b1,W2,b2 */
    unsigned spatial_kernel; /* Runtime-only: 0 reference, 1 spatial, 2 phase,
                              * 3 reuse, 4 rows, 5 packed binary, 6 binary+sign.
                              * Model file and ID are unchanged. */
    struct tile_layer layers[16];
};
int tile_model_load(struct tile_model *, const char *);
void tile_encode(const struct tile_model *, const uint8_t *, int8_t *);
void tile_decode(const struct tile_model *, const int8_t *, uint8_t *);
#ifdef TILE_PROFILE
extern uint64_t tile_layer_ns[16], tile_layer_calls[16];
#ifdef TILE_COMPONENT_PROFILE
extern uint64_t tile_conv_ns[16],tile_activation_ns[16];
#endif
#endif
#endif
