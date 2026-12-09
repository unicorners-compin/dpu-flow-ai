#ifndef R_SOCKET_WIRE_V2_H
#define R_SOCKET_WIRE_V2_H
#include <stdint.h>
#include <string.h>
#include <arpa/inet.h>
#define TN2_PAYLOAD 768u
#define TN2_TILES 256u
#define TN2_DATAGRAM_MAX 832u
#define TN2_WIRE_EXTRA 66u /* IPv4/UDP28 + Ethernet14 + FCS/preamble/IFG24 */
enum tn2_kind { TN2_SUBMIT=1,TN2_DATA=2,TN2_ACK=3,TN2_NACK=4,TN2_STOP=5,
 TN2_END=6,TN2_END_ACK=7,TN2_EXPIRED=8,TN2_READY=9,TN2_HOST_SCORE=10 };
enum { TN2_MODE_MASK=3, TN2_RX_DROP=4, TN2_HOST_PLACEMENT=8 };
struct __attribute__((packed)) tn2_header {
 uint8_t magic[4],version,kind,flags,task;
 uint32_t run,session,frame;
 uint16_t tile,rank,attempt,episode,payload_bytes,total_tiles;
};
struct __attribute__((packed)) tn2_end {
 uint8_t transmitted[32];uint32_t data_attempts;uint16_t ranks,reason;
};
_Static_assert(sizeof(struct tn2_header)==32,"wire v2 header must preserve data wire size");
_Static_assert(sizeof(struct tn2_end)==40,"end body size");
static inline int tn2_validate(const void *packet,unsigned size) {
 if(!packet||size<32||size>TN2_DATAGRAM_MAX)return -1;
 const struct tn2_header *h=packet;unsigned payload=ntohs(h->payload_bytes);
 if(memcmp(h->magic,"TNIC",4)||h->version!=2||h->task<1||h->task>2||
    !ntohl(h->run)||!ntohl(h->session)||ntohs(h->total_tiles)!=256||
    payload+32!=size||(h->flags&~15u)||(h->flags&3)>2||!ntohs(h->attempt))return -1;
 if((h->flags&TN2_RX_DROP)&&h->kind!=TN2_NACK)return -1;
 switch(h->kind) {
 case TN2_DATA:case TN2_SUBMIT:
  return payload==768&&ntohs(h->tile)<256&&ntohs(h->rank)<256?0:-1;
 case TN2_HOST_SCORE:return payload==4&&ntohs(h->tile)<256?0:-1;
 case TN2_END:case TN2_END_ACK:case TN2_EXPIRED:
  return payload==40&&ntohs(h->rank)<=256?0:-1;
 case TN2_ACK:case TN2_NACK:return !payload&&ntohs(h->rank)<256&&ntohs(h->tile)<256?0:-1;
 case TN2_STOP:case TN2_READY:return !payload?0:-1;
 default:return -1;
 }
}
static inline struct tn2_header tn2_make(uint8_t kind,uint8_t flags,uint8_t task,
 uint32_t run,uint32_t session,uint32_t frame,unsigned tile,unsigned rank,
 unsigned attempt,unsigned episode,unsigned payload) {
 struct tn2_header h;memset(&h,0,sizeof(h));memcpy(h.magic,"TNIC",4);
 h.version=2;h.kind=kind;h.flags=flags;h.task=task;h.run=htonl(run);
 h.session=htonl(session);h.frame=htonl(frame);h.tile=htons((uint16_t)tile);
 h.rank=htons((uint16_t)rank);h.attempt=htons((uint16_t)attempt);
 h.episode=htons((uint16_t)episode);h.payload_bytes=htons((uint16_t)payload);h.total_tiles=htons(256);return h;
}
#endif
