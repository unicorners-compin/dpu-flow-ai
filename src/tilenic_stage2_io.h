#ifndef TILENIC_STAGE2_IO_H
#define TILENIC_STAGE2_IO_H
/* Same wire protocol on CPU loopback and a compile-time DPDK backend.
 * CPU builds reject every non-loopback address. No device initialization occurs
 * unless explicitly built with TN_STAGE2_DPDK and subsequently executed. */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>
#include "r_socket_wire_v2.h"
static inline uint64_t tn2_now(void){struct timespec t;if(clock_gettime(CLOCK_MONOTONIC,&t))abort();return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static inline void tn2_fail(const char *s){fprintf(stderr,"FATAL %s\n",s);exit(2);}
#ifdef TN_STAGE2_DPDK
#include <rte_ethdev.h>
#include <rte_ip.h>
#include <rte_udp.h>
#include <rte_mbuf.h>
#include <rte_eal.h>
#include <rte_launch.h>
#include "pipeline_dispatch.h"
struct tn2_peer {uint32_t ip;uint16_t port;uint8_t mac[6];};
struct tn2_io {unsigned relay;uint16_t ports[2];struct rte_mempool *pool;struct rte_ether_addr macs[2];};
static inline void tn2_io_open(struct tn2_io *io,unsigned relay,const char *front,const char *back,const char *peer_front,const char *peer_back){
 (void)front;(void)back;(void)peer_front;(void)peer_back;memset(io,0,sizeof(*io));io->relay=relay;
 if(rte_lcore_count()!=2||rte_eth_dev_count_avail()!=2||rte_eth_dev_get_port_by_name(relay?"0002:0f:00.3":"0002:0f:00.2",&io->ports[0])||rte_eth_dev_get_port_by_name("0002:02:00.0",&io->ports[1]))tn2_fail("DPDK port/core identity");
 io->pool=rte_pktmbuf_pool_create("tn2_pool",2047,0,0,RTE_MBUF_DEFAULT_BUF_SIZE,rte_socket_id());if(!io->pool)tn2_fail("mbuf pool");
 struct rte_eth_conf conf={0};
 /* Same physical-before-SDP setup order and 256-entry queues as Stage1. */
 for(unsigned init=0;init<2;init++){unsigned k=1-init;uint16_t p=io->ports[k];
  fprintf(stderr,"TN2_INIT configure side=%u port=%u\n",k,p);
  if(rte_eth_dev_configure(p,1,1,&conf)||rte_eth_rx_queue_setup(p,0,256,rte_socket_id(),NULL,io->pool)||rte_eth_tx_queue_setup(p,0,256,rte_socket_id(),NULL))tn2_fail("DPDK queue setup");
  fprintf(stderr,"TN2_INIT start side=%u port=%u\n",k,p);
  if(rte_eth_dev_start(p)||rte_eth_macaddr_get(p,&io->macs[k]))tn2_fail("DPDK port start/MAC");
  fprintf(stderr,"TN2_INIT ready side=%u port=%u\n",k,p);
 }
}
static inline int tn2_io_receive(struct tn2_io *io,unsigned side,uint8_t *out,struct tn2_peer *peer){
 struct rte_mbuf *m;if(!rte_eth_rx_burst(io->ports[side],0,&m,1))return 0;int result=0;
 if(!rte_pktmbuf_linearize(m)&&rte_pktmbuf_pkt_len(m)>=74){uint8_t *p=rte_pktmbuf_mtod(m,uint8_t*);struct rte_ipv4_hdr *ip=(void*)(p+14);struct rte_udp_hdr *udp=(void*)(ip+1);
 unsigned length=ntohs(udp->dgram_len);
 if(p[12]==8&&!p[13]&&ip->version_ihl==0x45&&ip->next_proto_id==17&&!(ntohs(ip->fragment_offset)&0x3fff)&&!rte_ipv4_cksum(ip)&&length>=40&&length<=TN2_DATAGRAM_MAX+8&&ntohs(ip->total_length)==length+20&&rte_pktmbuf_pkt_len(m)==length+34&&(!udp->dgram_cksum||!rte_ipv4_udptcp_cksum_verify(ip,udp))){
  memcpy(out,udp+1,length-8);peer->ip=ip->src_addr;peer->port=udp->src_port;memcpy(peer->mac,p+6,6);result=(int)length-8;
 }}rte_pktmbuf_free(m);return result;
}
static inline void tn2_io_send(struct tn2_io *io,unsigned side,const uint8_t *data,unsigned size,const struct tn2_peer *override){
 struct rte_mbuf *m=rte_pktmbuf_alloc(io->pool);if(!m)tn2_fail("TX mbuf allocation");uint8_t *p=(uint8_t*)rte_pktmbuf_append(m,(uint16_t)(size+42));if(!p)tn2_fail("TX append");memset(p,0,size+42);
 uint8_t dest[6];uint32_t src,dst;uint16_t sport=htons(23992),dport;
 if(!side){src=htonl(io->relay?0xc6123406:0xc6123502);dst=htonl(io->relay?0xc6123405:0xc6123501);dport=htons(io->relay?23993:23992);uint8_t host[6]={2,0x53,0,0,io->relay?0xb8:0x16,io->relay?0x11:0x10};memcpy(dest,host,6);}
 else {src=htonl(io->relay?0xc6123502:0xc6123501);dst=htonl(io->relay?0xc6123501:0xc6123502);dport=htons(23992);uint8_t mac[6]={2,0xdc,0,0,io->relay?0x53:0x52,0};memcpy(dest,mac,6);}
 if(override){dst=override->ip;dport=override->port;memcpy(dest,override->mac,6);}
 memcpy(p,dest,6);memcpy(p+6,io->macs[side].addr_bytes,6);p[12]=8;
 struct rte_ipv4_hdr *ip=(void*)(p+14);ip->version_ihl=0x45;ip->total_length=htons((uint16_t)(size+28));ip->time_to_live=64;ip->next_proto_id=17;ip->src_addr=src;ip->dst_addr=dst;ip->hdr_checksum=rte_ipv4_cksum(ip);
 struct rte_udp_hdr *u=(void*)(ip+1);u->src_port=sport;u->dst_port=dport;u->dgram_len=htons((uint16_t)(size+8));memcpy(u+1,data,size);u->dgram_cksum=rte_ipv4_udptcp_cksum(ip,u);
 uint64_t limit=tn2_now()+UINT64_C(5000000000);while(!rte_eth_tx_burst(io->ports[side],0,&m,1))if(tn2_now()>limit)tn2_fail("TX timeout");
}
static inline void tn2_io_close(struct tn2_io *io){for(unsigned k=0;k<2;k++){rte_eth_dev_stop(io->ports[k]);rte_eth_dev_close(io->ports[k]);}rte_mempool_free(io->pool);}
#else
#include <sys/socket.h>
#include <fcntl.h>
#include <unistd.h>
struct tn2_peer {struct sockaddr_in address;};
struct tn2_io {int fd[2];struct tn2_peer peers[2];};
static inline struct sockaddr_in tn2_address(const char *text){
 char ip[64];unsigned port;char tail;if(sscanf(text,"%63[^:]:%u%c",ip,&port,&tail)!=2||port>65535)tn2_fail("invalid endpoint");
 struct sockaddr_in a={0};a.sin_family=AF_INET;a.sin_port=htons((uint16_t)port);
 if(inet_pton(AF_INET,ip,&a.sin_addr)!=1||(ntohl(a.sin_addr.s_addr)>>24)!=127)tn2_fail("CPU backend permits loopback only");return a;
}
static inline void tn2_io_open(struct tn2_io *io,unsigned relay,const char *front,const char *back,const char *peer_front,const char *peer_back){
 (void)relay;const char *binds[2]={front,back},*peers[2]={peer_front,peer_back};
 for(unsigned i=0;i<2;i++){io->fd[i]=socket(AF_INET,SOCK_DGRAM,0);if(io->fd[i]<0)tn2_fail("socket");int bytes=4*1024*1024;if(setsockopt(io->fd[i],SOL_SOCKET,SO_RCVBUF,&bytes,sizeof(bytes)))tn2_fail("socket buffer");
  struct sockaddr_in a=tn2_address(binds[i]);if(bind(io->fd[i],(void*)&a,sizeof(a))||fcntl(io->fd[i],F_SETFL,O_NONBLOCK))tn2_fail("loopback bind");io->peers[i].address=tn2_address(peers[i]);}
}
static inline int tn2_io_receive(struct tn2_io *io,unsigned side,uint8_t *out,struct tn2_peer *peer){
 socklen_t length=sizeof(peer->address);ssize_t n=recvfrom(io->fd[side],out,TN2_DATAGRAM_MAX,0,(void*)&peer->address,&length);
 if(n<0){if(errno==EAGAIN||errno==EWOULDBLOCK)return 0;tn2_fail("recvfrom");}return (int)n;
}
static inline void tn2_io_send(struct tn2_io *io,unsigned side,const uint8_t *data,unsigned size,const struct tn2_peer *override){
 const struct tn2_peer *peer=override?override:&io->peers[side];if(sendto(io->fd[side],data,size,0,(void*)&peer->address,sizeof(peer->address))!=(ssize_t)size)tn2_fail("sendto");
}
static inline void tn2_io_close(struct tn2_io *io){close(io->fd[0]);close(io->fd[1]);}
#endif
#endif
