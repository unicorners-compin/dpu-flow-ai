#ifndef TILE_WIRE_H
#define TILE_WIRE_H
#include <stdint.h>
#define TILE_PORT 9024
#define TILE_RETURN_PORT 9025
#define TILE_VERSION 2
enum { TILE_RAW=0,TILE_LATENT=1,TILE_DECODED=2,TILE_BYPASS=3 };
/* All multibyte fields use network order; RGB is interleaved, latent is CHW. */
struct __attribute__((packed)) tile_header {
    char magic[4];
    uint8_t version,kind;
    uint16_t header_length;
    uint32_t model_id,image_id,tile_id;
    uint16_t width,height,x,y;
    uint64_t sent_ns;
    uint16_t raw_length,data_length;
    uint32_t encode_ns,decode_ns;
};
_Static_assert(sizeof(struct tile_header)==48,"wire header");
#endif
