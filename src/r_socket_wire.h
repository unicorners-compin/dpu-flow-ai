#ifndef R_SOCKET_WIRE_H
#define R_SOCKET_WIRE_H
#include <stdint.h>
struct __attribute__((packed)) r_image_header {
 char magic[4]; uint8_t version,kind; uint16_t header_bytes;
 uint32_t session,frame,tile;
 uint16_t task,width,height,tile_width,tile_height,payload_bytes;
};
_Static_assert(sizeof(struct r_image_header)==32,"r_socket wire v1");
#endif
