#ifndef VEHICULAR_FRAME_CODEC_H
#define VEHICULAR_FRAME_CODEC_H
#include <stddef.h>
#include <stdint.h>
int veh_jpeg_encode(const uint8_t *,unsigned,uint8_t **,size_t *);
int veh_jpeg_decode(const uint8_t *,size_t,uint8_t *);
#endif
