#include "scorer_compact.h"
#include <math.h>
#include <string.h>

/* Same padding, threshold, sign-at-zero, and gain/bias as sv1_analyze.
 * A direct-FP32 control separates direct RGB preprocessing from representation.
 * Only the first fixed 9->16, 3x3, stride-2 binary layer is supported. */
static void analyze(const struct sv1_model *m, const uint8_t *rgb,
                    uint8_t *base, float *f32, int8_t *i8, uint64_t *bits) {
    const struct sv1_layer *l = &m->layer[0];
    for (unsigned c = 0; c < 3; c++) {
        unsigned sum = 0;
        for (unsigned p = 0; p < 256; p++) sum += rgb[p*3+c];
        base[c] = (uint8_t)((sum+128)/256);
    }
    if (bits) memset(bits, 0, 16*sizeof(*bits));
    for (unsigned y = 0; y < 8; y++) for (unsigned x = 0; x < 8; x++) {
        uint64_t patch[2] = {0}, mask[2] = {0};
        unsigned index = 0;
        for (unsigned c = 0; c < 9; c++)
            for (unsigned ky = 0; ky < 3; ky++) for (unsigned kx = 0; kx < 3; kx++, index++) {
                int yy = (int)(y*2+ky)-1, xx = (int)(x*2+kx)-1;
                if (yy < 0 || xx < 0 || yy >= 16 || xx >= 16) continue;
                uint64_t bit = UINT64_C(1) << (index%64);
                mask[index/64] |= bit;
                if (rgb[(yy*16+xx)*3+c%3] >= 64*(c/3+1)) patch[index/64] |= bit;
            }
        for (unsigned c = 0; c < 16; c++) {
            int sum = 0;
            for (unsigned j = 0; j < 2; j++)
                sum += __builtin_popcountll(mask[j])-2*__builtin_popcountll((patch[j]^l->bits[c][j])&mask[j]);
            float v = (float)sum*l->gain[c]+l->bias[c];
            int positive = v >= 0;
            unsigned p = y*8+x;
            if (f32) f32[c*64+p] = positive ? 1.f : -1.f;
            if (i8) i8[c*64+p] = positive ? 1 : -1;
            if (bits && positive) bits[c] |= UINT64_C(1) << p;
        }
    }
}
void scorer_direct_f32(const struct sv1_model *m, const uint8_t *r, uint8_t *b, float *h) {
    analyze(m,r,b,h,NULL,NULL);
}
void scorer_direct_i8(const struct sv1_model *m, const uint8_t *r, uint8_t *b, int8_t *h) {
    analyze(m,r,b,NULL,h,NULL);
}
void scorer_direct_bits(const struct sv1_model *m, const uint8_t *r, uint8_t *b, uint64_t *h) {
    analyze(m,r,b,NULL,NULL,h);
}

/* Preserve the FP32 head's original operation order. No quantization here. */
static void head(const struct sv1_model *m, float *f, const uint8_t *base,
                 unsigned i, float *g) {
    float hidden[32]; const float *p = m->local;
    const unsigned quota[3] = {191,17,48};
    for (unsigned c=0;c<3;c++) f[32+c]=base[c]/255.f;
    f[35]=(i%16+.5f)/16; f[36]=(i/16+.5f)/16;
    for (unsigned c=0;c<3;c++) f[37+c]=quota[c]/256.f;
    for (unsigned j=0;j<32;j++) {
        float v=0;
        for (unsigned k=0;k<40;k++) v+=p[j*40+k]*f[k];
        hidden[j]=tanhf(v+p[1280+j]);
    }
    for (unsigned j=0;j<2;j++) {
        float v=0;
        for (unsigned k=0;k<32;k++) v+=p[1312+j*32+k]*hidden[k];
        g[j]=sinhf(v+p[1376+j])*m->scale;
    }
}
void scorer_head_i8(const struct sv1_model *m, const int8_t *h, const uint8_t *b,
                    unsigned i, float *g) {
    float f[40];
    for (unsigned c=0;c<16;c++) {
        int sum=0, mx=-1;
        for (unsigned j=0;j<64;j++) {
            int v=h[c*64+j]; sum+=v; if (v>mx) mx=v;
        }
        f[c]=sum/64.f; f[16+c]=(float)mx;
    }
    head(m,f,b,i,g);
}
void scorer_head_bits(const struct sv1_model *m, const uint64_t *h, const uint8_t *b,
                      unsigned i, float *g) {
    float f[40];
    for (unsigned c=0;c<16;c++) {
        f[c]=(2*__builtin_popcountll(h[c])-64)/64.f;
        f[16+c]=h[c] ? 1.f : -1.f;
    }
    head(m,f,b,i,g);
}
