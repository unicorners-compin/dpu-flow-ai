/* Whole-RGB input over SDP; action selection and codec execute on the DPU.
 * IPv6 on the direct link, IPv4 on existing SDP, fixed 32-byte tile records.
 * Buffered baseline or 64-tile causal stream; ordered release and explicit drains.
 */
#include "sv1_model.h"
#include "decoder_screen.h"
#ifdef VEHICULAR_FRAME_CODEC
#include "vehicular_frame_codec.h"
static struct {uint8_t *code;size_t size;uint8_t rgb[196608],seen[256];unsigned total,received;uint32_t id;} whole;
#endif
#include <arpa/inet.h>
#include <endian.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <rte_eal.h>
#include <rte_ethdev.h>
#include <rte_ether.h>
#include <rte_ip.h>
#include <rte_udp.h>
#include <rte_mbuf.h>
#include <rte_lcore.h>
#include <rte_launch.h>
#include "tile_dispatch.h"

struct __attribute__((packed)) header {char magic[4];uint32_t frame;uint64_t model;uint16_t seq,count;uint32_t crc;uint16_t tile;uint8_t mode,flags;uint16_t length,reserved;};
_Static_assert(sizeof(struct header)==32,"wire header");
struct job {struct header h;unsigned type,worker,bytes;uint64_t issued,compute,ticket;float gains[2];uint8_t rgb[768],data[768],base[3];float hidden[1024];};
static struct sv1_model model;
static struct ds_model decoders[5];static unsigned decoder_index,decoder_available;
static struct sv1_online online;
static struct {uint64_t accepted,decided,released,retired,highwater;unsigned input_tile,w,r;uint32_t input_frame;uint8_t flags;struct job *ready[64];struct rte_mbuf *out[64];} stream;
struct legacy_buffer {uint8_t tiles[256][768],rgb[196608];float cache[256][1024];};
static struct legacy_buffer *buffer;
static struct tile_dispatch dispatch;
static struct rte_mempool *packets,*jobs;
static uint16_t sdp,physical;static unsigned node,workers,staged=1;
static struct rte_ether_addr front,remote,back,host;
static _Atomic int stop,worker_stop;
static uint64_t rate=100000000,eligible,flight,processed,invalid,failed,wire,compute,wait_ns,worker_count[17];
static struct {unsigned phase,received,next,release,policy,quota,packets;uint32_t id;uint64_t began,fill,plan,first;uint8_t seen[256],actions[256];struct header h;struct rte_mbuf *out[256];} frame;
static struct rte_mbuf *pending[512];static unsigned head,count;
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void halt(int sig){(void)sig;stop=1;}
static uint32_t crc32_bytes(const uint8_t *p,unsigned n){uint32_t c=~0u;while(n--){c^=*p++;for(unsigned k=0;k<8;k++)c=(c>>1)^((0u-(c&1))&0xedb88320u);}return ~c;}
static uint32_t ip4(unsigned third,unsigned last){char s[40];snprintf(s,sizeof(s),"198.18.%u.%u",third,last);struct in_addr a;inet_pton(AF_INET,s,&a);return a.s_addr;}
static void ip6(unsigned n,uint8_t *out){char s[40];snprintf(s,sizeof(s),"fd00:24::%u",n);inet_pton(AF_INET6,s,out);}
static struct rte_ether_addr mac(const char *s){struct rte_ether_addr a;unsigned q[6];if(sscanf(s,"%x:%x:%x:%x:%x:%x",q,q+1,q+2,q+3,q+4,q+5)!=6)rte_exit(1,"bad MAC\n");for(unsigned i=0;i<6;i++)a.addr_bytes[i]=(uint8_t)q[i];return a;}
static struct rte_mbuf *packet(struct header h,const uint8_t *data,unsigned n,int physical_link){
 struct rte_mbuf *m=rte_pktmbuf_alloc(packets);if(!m)return NULL;
 unsigned ih=physical_link?40:20,len=14+ih+8+32+n;struct rte_ether_hdr *e=(void*)rte_pktmbuf_append(m,len);if(!e){rte_pktmbuf_free(m);return NULL;}
 e->src_addr=physical_link?front:back;e->dst_addr=physical_link?remote:host;
 struct rte_udp_hdr *u=(void*)((uint8_t*)(e+1)+ih);u->src_port=htons(9030);u->dst_port=htons(physical_link?9030:9032);u->dgram_len=htons(8+32+n);u->dgram_cksum=0;
 h.length=htons(n);h.crc=htonl(crc32_bytes(data,n));memcpy(u+1,&h,32);memcpy((uint8_t*)(u+1)+32,data,n);
 if(physical_link){e->ether_type=htons(RTE_ETHER_TYPE_IPV6);struct rte_ipv6_hdr *ip=(void*)(e+1);memset(ip,0,40);ip->vtc_flow=htonl(6u<<28);ip->payload_len=htons(8+32+n);ip->proto=17;ip->hop_limits=64;ip6(52,ip->src_addr);ip6(53,ip->dst_addr);u->dgram_cksum=rte_ipv6_udptcp_cksum(ip,u);}
 else{e->ether_type=htons(RTE_ETHER_TYPE_IPV4);struct rte_ipv4_hdr *ip=(void*)(e+1);memset(ip,0,20);ip->version_ihl=0x45;ip->total_length=htons(len-14);ip->time_to_live=64;ip->next_proto_id=17;ip->src_addr=ip4(53,2);ip->dst_addr=ip4(53,1);ip->hdr_checksum=rte_ipv4_cksum(ip);u->dgram_cksum=rte_ipv4_udptcp_cksum(ip,u);}
 return m;
}
static void send_host(struct rte_mbuf *m){if(!m){failed++;return;}if(rte_eth_tx_burst(sdp,0,&m,1)!=1){failed++;rte_pktmbuf_free(m);}}
static void infer(struct job *j){
 uint64_t t=now();
#ifdef VEHICULAR_FRAME_CODEC
 if(j->type==50){
  free(whole.code);whole.code=NULL;whole.size=0;
  if(frame.policy==12){whole.code=malloc(196608);if(!whole.code)j->type=99;else{memcpy(whole.code,buffer->rgb,196608);whole.size=196608;}}
  else{unsigned quality[]={10,30,50,70,90};if(veh_jpeg_encode(buffer->rgb,quality[frame.quota],&whole.code,&whole.size))j->type=99;}
 }else if(j->type==51){
  if((j->h.flags>>4)==12){if(whole.size!=196608)j->type=99;else memcpy(whole.rgb,whole.code,196608);}
  else if(veh_jpeg_decode(whole.code,whole.size,whole.rgb))j->type=99;
 }else
#endif
 if(j->type==40){if((j->h.flags>>4)!=10){sv1_analyze(&model,j->rgb,j->base,j->hidden);if((j->h.flags>>4)==7)sv1_local_score(&model,j->hidden,j->base,ntohs(j->h.tile),j->gains);}}
 else if(j->type==41){if(j->h.mode==2){memcpy(j->data,j->rgb,768);j->bytes=768;}else j->bytes=sv1_encode_finish(&model,j->base,j->hidden,j->h.mode,j->data);}
 else if(j->type==1){if(sv1_plan(&model,buffer->rgb,frame.policy,frame.quota,frame.actions,NULL,&buffer->cache[0][0]))j->type=99;}
 else if(j->type==2){
  if(j->h.mode==2){memcpy(j->data,j->rgb,768);j->bytes=768;}
  else if(frame.policy>=5){j->bytes=sv1_encode_finish(&model,j->base,j->hidden,j->h.mode,j->data);}
  else if(staged){sv1_analyze(&model,j->rgb,j->base,j->hidden);j->type=20;}
  else j->bytes=sv1_encode(&model,j->rgb,j->h.mode,j->data);
 }else if(j->type==21)j->bytes=sv1_encode_finish(&model,j->base,j->hidden,j->h.mode,j->data);
 else if(j->type==3){
  if(decoder_available){ds_first(&decoders[decoder_index],j->data,j->h.mode,j->hidden);if(staged&&j->h.mode<2)j->type=30;else ds_last(&decoders[decoder_index],j->data,j->h.mode,j->hidden,j->rgb);}
  else if(staged&&j->h.mode<2){if(sv1_decode_first(&model,j->data,j->bytes,j->h.mode,j->hidden,j->base))j->type=99;else j->type=30;}
  else if(sv1_decode(&model,j->data,j->bytes,j->h.mode,j->rgb))j->type=99;
 }else if(j->type==31){if(decoder_available)ds_last(&decoders[decoder_index],j->data,j->h.mode,j->hidden,j->rgb);else sv1_decode_last(&model,j->hidden,j->base,j->rgb);}
 j->compute=now()-t;j->issued=t-j->issued;
}
static int worker(void *arg){unsigned port=(unsigned)(uintptr_t)arg;while(!worker_stop){struct tile_task t;if(dispatch_take(&dispatch,port,&t)){rte_pause();continue;}struct job *j=t.ptr;j->worker=port;infer(j);dispatch_complete(&dispatch,port,&t);}return 0;}
static void submit(struct job *j){j->issued=now();flight++;if(dispatch_submit(&dispatch,j)){flight--;failed++;rte_mempool_put(jobs,j);}}
static void finish(struct job *j){
 flight--;worker_count[j->worker]++;compute+=j->compute;wait_ns+=j->issued;
 if(j->type==99||stop){failed++;if(j->type==99)frame.phase=0;rte_mempool_put(jobs,j);return;}
#ifdef VEHICULAR_FRAME_CODEC
 if(j->type==50){
  if(!whole.size||whole.size>256*1168){failed++;stop=1;rte_mempool_put(jobs,j);return;}
  frame.packets=(whole.size+1167)/1168;
  for(unsigned i=0;i<frame.packets;i++){unsigned n=whole.size-i*1168;if(n>1168)n=1168;struct header h=frame.h;h.seq=h.tile=htons(i);h.count=htons(frame.packets);h.mode=3;frame.out[i]=packet(h,whole.code+i*1168,n,1);if(!frame.out[i])stop=1;}
  frame.phase=4;frame.release=0;rte_mempool_put(jobs,j);return;
 }
 if(j->type==51){
  for(unsigned i=0;i<256;i++){uint8_t tile[768];for(unsigned y=0;y<16;y++)memcpy(tile+y*48,whole.rgb+(((i/16)*16+y)*256+(i%16)*16)*3,48);struct header h=j->h;h.seq=h.tile=htons(i);h.count=htons(1);h.mode=2;h.reserved=htons(3);send_host(packet(h,tile,768,0));processed++;}
  frame.phase=0;whole.received=0;rte_mempool_put(jobs,j);return;
 }
#endif
 if(j->type==40){stream.ready[j->ticket%64]=j;return;}
 if(j->type==1){frame.plan=j->compute;frame.phase=3;frame.next=frame.release=0;rte_mempool_put(jobs,j);return;}
 if(j->type==20||j->type==30){j->type++;submit(j);return;}
 processed++;
 if(node==52){struct rte_mbuf *m=packet(j->h,j->data,j->bytes,1);if(!m){failed++;stop=1;}else if(j->type==41)stream.out[j->ticket%64]=m;else frame.out[ntohs(j->h.tile)]=m;}
 else{j->h.reserved=htons(j->h.mode);j->h.mode=2;send_host(packet(j->h,j->rgb,768,0));}
 rte_mempool_put(jobs,j);
}
static void release_jobs(void){
 if(frame.phase==4){while(frame.release<frame.packets&&count<512){pending[(head+count)%512]=frame.out[frame.release];frame.out[frame.release++]=NULL;count++;}if(frame.release==frame.packets&&!count)frame.phase=0;return;}
 if(frame.phase!=3)return;
 for(unsigned k=0;k<16&&frame.next<256&&flight+count<384;k++){
  struct job *j;if(rte_mempool_get(jobs,(void**)&j))break;unsigned i=frame.next++;
  memset(j,0,sizeof(*j));j->h=frame.h;j->h.seq=j->h.tile=htons(i);j->h.mode=frame.actions[i];j->type=2;memcpy(j->rgb,buffer->tiles[i],768);
  if(frame.policy>=5&&j->h.mode<2){memcpy(j->hidden,buffer->cache[i],sizeof(j->hidden));for(unsigned c=0;c<3;c++){unsigned sum=0;for(unsigned p=0;p<256;p++)sum+=j->rgb[p*3+c];j->base[c]=(sum+128)/256;}}
  submit(j);
 }
 while(frame.release<256&&frame.out[frame.release]&&count<512){pending[(head+count)%512]=frame.out[frame.release];frame.out[frame.release++]=NULL;count++;}
 if(frame.release==256&&!flight&&!count)frame.phase=0;
}
static void stream_release(void){
 while(stream.decided<stream.accepted){
  unsigned slot=stream.decided%64;struct job *j=stream.ready[slot];if(!j)break;
  unsigned i=ntohs(j->h.tile),policy=j->h.flags>>4;if(!i){stream.w=17;stream.r=48;}
  int action;
  if(policy==7)action=sv1_online_choose(&online,i,stream.w,stream.r,j->gains);
  else if(policy==8){unsigned rev=0;for(unsigned b=0;b<8;b++)rev|=((i>>b)&1)<<(7-b);action=rev<48?2:rev<65?1:0;}
  else action=policy==10?2:policy==13?1:0;
  if(action<0){failed++;stop=1;return;}
  if(policy==7||policy==8){stream.w-=action==1;stream.r-=action==2;if(i==255&&(stream.w||stream.r)){failed++;stop=1;return;}}
  stream.ready[slot]=NULL;stream.decided++;j->h.mode=(uint8_t)action;j->type=41;submit(j);
 }
 while(stream.released<stream.decided&&stream.out[stream.released%64]&&count<512){unsigned slot=stream.released%64;pending[(head+count)%512]=stream.out[slot];stream.out[slot]=NULL;stream.released++;count++;}
}
static int control(struct rte_mbuf *m,struct rte_ether_hdr *e,struct rte_ipv4_hdr *ip,struct rte_udp_hdr *u,unsigned bytes){
 if(bytes!=16||(memcmp(u+1,"V1ST",4)&&memcmp(u+1,"V1CF",4)))return 0;
 if(!memcmp(u+1,"V1CF",4)){
  uint32_t values[3];memcpy(values,(uint8_t*)(u+1)+4,12);uint32_t bps=ntohl(values[0]),mapping=ntohl(values[1]);
  unsigned di=ntohl(values[2]);if(frame.phase||flight||count||stream.accepted!=stream.retired||stream.input_tile||bps<100000||bps>1000000000||mapping>1||di>4||(node==53&&di&&!decoder_available))return 0;rate=bps;staged=mapping;decoder_index=di;
 }
 unsigned active=0;for(unsigned i=1;i<=workers;i++)if(worker_count[i])active++;
 char body[1400];int n=snprintf(body,sizeof(body),"{\"node\":%u,\"model_id\":\"%016lx\",\"workers\":%u,\"active_workers\":%u,\"rate\":%lu,\"staged\":%u,\"phase\":%u,\"inflight\":%lu,\"queued\":%u,\"processed\":%lu,\"invalid\":%lu,\"failed\":%lu,\"wire_bytes\":%lu,\"compute_ns\":%lu,\"queue_ns\":%lu,\"frame\":%u,\"fill_ns\":%lu,\"plan_ns\":%lu,\"first_tx_ns\":%lu,\"online_slots\":%lu,\"online_highwater\":%lu,\"table_id\":\"%016lx\",\"legacy_buffer_bytes\":%lu}",node,model.id,workers,active,rate,staged,frame.phase,flight,count,processed,invalid,failed,wire,compute,wait_ns,ntohl(frame.id),frame.fill,frame.plan,frame.first,stream.accepted-stream.retired,stream.highwater,online.id,buffer?(unsigned long)sizeof(*buffer):0UL);
 if(n>0&&(unsigned)n<sizeof(body)){struct rte_eth_stats ps={0},ss={0};rte_eth_stats_get(physical,&ps);rte_eth_stats_get(sdp,&ss);n--;n+=snprintf(body+n,sizeof(body)-n,",\"decoder_index\":%u,\"external_decoders\":%u,\"phy_tx_packets\":%lu,\"phy_tx_bytes\":%lu,\"phy_rx_packets\":%lu,\"phy_rx_bytes\":%lu,\"phy_missed\":%lu,\"phy_errors\":%lu,\"sdp_tx_packets\":%lu,\"sdp_tx_bytes\":%lu}",decoder_index,decoder_available,ps.opackets,ps.obytes,ps.ipackets,ps.ibytes,ps.imissed,ps.ierrors+ps.oerrors,ss.opackets,ss.obytes);}
 if(n<0||(unsigned)n>=sizeof(body)||!rte_pktmbuf_append(m,(unsigned)n-bytes))return 0;memcpy(u+1,body,n);
 struct rte_ether_addr ma=e->src_addr;e->src_addr=e->dst_addr;e->dst_addr=ma;uint32_t ia=ip->src_addr;ip->src_addr=ip->dst_addr;ip->dst_addr=ia;uint16_t po=u->src_port;u->src_port=u->dst_port;u->dst_port=po;
 ip->total_length=htons(28+n);u->dgram_len=htons(8+n);ip->hdr_checksum=0;ip->hdr_checksum=rte_ipv4_cksum(ip);u->dgram_cksum=0;send_host(m);return 1;
}
int main(int argc,char **argv){
 const char *ns=getenv("TILE_NODE"),*ms=getenv("TILE_MODEL"),*hm=getenv("TILE_HOST_MAC");if(!ns||!ms||!hm)return 2;node=atoi(ns);if(node!=52&&node!=53)return 2;
 workers=getenv("TILE_WORKERS")?atoi(getenv("TILE_WORKERS")):16;if(workers!=16)return 2;
 if(sv1_load(&model,ms))return 3;const char *table=getenv("TILE_ONLINE_TABLE");if(node==52&&(!table||sv1_online_load(&online,table)))return 3;
 const char *dd=getenv("TILE_DECODERS_DIR");if(node==53&&dd){const char *names[]={"original","fp32-high","bnn-high","fp32-low","bnn-low"};for(unsigned i=0;i<5;i++){char path[1024];if(snprintf(path,sizeof(path),"%s/%s.bin",dd,names[i])>=(int)sizeof(path)||ds_load(&decoders[i],path))return 3;}decoder_available=1;}
 if(rte_eal_init(argc,argv)<0)return 4;
 if(rte_eth_dev_count_avail()!=2||rte_lcore_count()!=workers+1||rte_eth_dev_get_port_by_name("0002:0f:00.2",&sdp)||rte_eth_dev_get_port_by_name("0002:02:00.0",&physical))rte_exit(1,"unexpected ports or cores\n");
 char s[40];snprintf(s,sizeof(s),"02:dc:00:00:%u:00",node);front=mac(s);snprintf(s,sizeof(s),"02:dc:00:00:%u:00",105-node);remote=mac(s);snprintf(s,sizeof(s),"02:dc:00:00:%u:fe",node);back=mac(s);host=mac(hm);
 packets=rte_pktmbuf_pool_create("sv1_packets",8191,256,0,RTE_MBUF_DEFAULT_BUF_SIZE,rte_socket_id());jobs=rte_mempool_create("sv1_jobs",511,sizeof(struct job),0,0,NULL,NULL,NULL,NULL,rte_socket_id(),0);if(!packets||!jobs)rte_exit(1,"pool failure\n");dispatch_init(&dispatch,workers,1);
 uint16_t ports[2]={sdp,physical};for(unsigned i=0;i<2;i++){uint16_t p=ports[i];struct rte_eth_conf c={0};if(rte_eth_dev_configure(p,1,1,&c)||rte_eth_rx_queue_setup(p,0,1024,rte_eth_dev_socket_id(p),NULL,packets)||rte_eth_tx_queue_setup(p,0,1024,rte_eth_dev_socket_id(p),NULL))rte_exit(1,"port setup\n");if(p==physical&&rte_eth_dev_default_mac_addr_set(p,&front))rte_exit(1,"MAC\n");if(rte_eth_dev_start(p))rte_exit(1,"start\n");if(p==physical){int rc=rte_eth_fec_set(p,RTE_ETH_FEC_MODE_CAPA_MASK(NOFEC));if(rc<0&&rc!=-ENOTSUP)rte_exit(1,"FEC\n");}rte_eth_promiscuous_enable(p);}
 signal(SIGINT,halt);signal(SIGTERM,halt);setvbuf(stdout,NULL,_IONBF,0);unsigned core,p=0;RTE_LCORE_FOREACH_WORKER(core)if(rte_eal_remote_launch(worker,(void*)(uintptr_t)++p,core))rte_exit(1,"worker launch\n");printf("READY SV1 node=%u workers=%u model=%016lx ipv6-direct\n",node,workers,model.id);
 while(!stop||flight){
  struct job *j;for(unsigned k=0;k<32&&!dispatch_done(&dispatch,(void**)&j);k++)finish(j);if(!stop){release_jobs();stream_release();}
  for(unsigned source=0;source<2&&!stop;source++){
   struct rte_mbuf *batch[32];unsigned n=rte_eth_rx_burst(ports[source],0,batch,32);
   for(unsigned k=0;k<n;k++){
    struct rte_mbuf *m=batch[k];if(rte_pktmbuf_linearize(m)||rte_pktmbuf_pkt_len(m)<42)goto bad;struct rte_ether_hdr *e=rte_pktmbuf_mtod(m,struct rte_ether_hdr*);struct rte_udp_hdr *u;unsigned bytes;
    if(e->ether_type==htons(RTE_ETHER_TYPE_IPV4)){
     struct rte_ipv4_hdr *ip=(void*)(e+1);unsigned len=ntohs(ip->total_length);
     if(source!=0||ip->version_ihl!=0x45||ip->next_proto_id!=17||len<28||len+14>rte_pktmbuf_pkt_len(m)||(ntohs(ip->fragment_offset)&0x3fff)||rte_ipv4_cksum(ip)||ip->src_addr!=ip4(node,1)||ip->dst_addr!=ip4(node,2))goto bad;
     u=(void*)(ip+1);if(ntohs(u->dgram_len)!=len-20||(u->dgram_cksum&&rte_ipv4_udptcp_cksum_verify(ip,u)))goto bad;bytes=len-28;
     if(u->dst_port==htons(9031)){if(control(m,e,ip,u,bytes))continue;goto bad;}
    }else if(e->ether_type==htons(RTE_ETHER_TYPE_IPV6)){
     if(node!=53||source!=1||rte_pktmbuf_pkt_len(m)<62)goto bad;struct rte_ipv6_hdr *ip=(void*)(e+1);uint8_t sip[16],dip[16];ip6(52,sip);ip6(53,dip);
     unsigned len=ntohs(ip->payload_len);if((ntohl(ip->vtc_flow)>>28)!=6||ip->proto!=17||len<8||len+54>rte_pktmbuf_pkt_len(m)||memcmp(ip->src_addr,sip,16)||memcmp(ip->dst_addr,dip,16))goto bad;
     u=(void*)(ip+1);if(ntohs(u->dgram_len)!=len||!u->dgram_cksum||rte_ipv6_udptcp_cksum_verify(ip,u))goto bad;bytes=len-8;
    }else goto bad;
    if(u->dst_port!=htons(9030)||bytes<32)goto bad;struct header h;memcpy(&h,u+1,32);unsigned tid=ntohs(h.tile),dl=ntohs(h.length);uint8_t *data=(uint8_t*)(u+1)+32;
    if(memcmp(h.magic,"SV11",4)||be64toh(h.model)!=model.id||h.seq!=h.tile||tid>=256||bytes!=32+dl||ntohl(h.crc)!=crc32_bytes(data,dl))goto bad;
#ifdef VEHICULAR_FRAME_CODEC
    if(node==53&&source==1&&h.mode==3){
     unsigned total=ntohs(h.count),policy=h.flags>>4;
     if((policy!=11&&policy!=12)||!total||total>256||tid>=total||!dl||dl>1168||(tid+1<total&&dl!=1168))goto bad;
     if(!whole.received){if(frame.phase)goto bad;free(whole.code);whole.code=calloc(total,1168);if(!whole.code)goto bad;whole.total=total;whole.id=h.frame;whole.size=0;memset(whole.seen,0,256);frame.phase=5;frame.h=h;}
     if(frame.phase!=5||h.frame!=whole.id||total!=whole.total||whole.seen[tid]||h.flags!=frame.h.flags)goto bad;
     whole.seen[tid]=1;whole.received++;memcpy(whole.code+tid*1168,data,dl);whole.size+=dl;
     if(whole.received==total){if(rte_mempool_get(jobs,(void**)&j)){failed++;goto bad;}memset(j,0,sizeof(*j));j->h=h;j->type=51;frame.phase=6;submit(j);}
     rte_pktmbuf_free(m);continue;
    }
#endif
    if(ntohs(h.count)!=1||h.mode>2||dl!=(h.mode==2?768u:h.mode==1?195u:51u))goto bad;
    if(node==52&&source==0&&h.mode==2){
     unsigned policy=h.flags>>4,qi=h.flags&15;if(policy>13||qi>4||h.reserved)goto bad;
#ifndef VEHICULAR_FRAME_CODEC
     if(policy==11||policy==12)goto bad;
#endif
     if(policy>=7&&policy!=11&&policy!=12){
      if(qi!=2||frame.phase||stream.accepted-stream.retired>=64||tid!=stream.input_tile||(tid&&(h.frame!=stream.input_frame||h.flags!=stream.flags)))goto bad;
      if(!tid){stream.input_frame=h.frame;stream.flags=h.flags;frame.began=now();frame.first=0;free(buffer);buffer=NULL;}
      if(rte_mempool_get(jobs,(void**)&j)){failed++;goto bad;}
      memset(j,0,sizeof(*j));j->h=h;j->ticket=stream.accepted++;j->type=40;memcpy(j->rgb,data,768);
      stream.input_tile=(tid+1)%256;uint64_t active=stream.accepted-stream.retired;if(active>stream.highwater)stream.highwater=active;
      submit(j);rte_pktmbuf_free(m);continue;
     }
     if(stream.accepted!=stream.retired||stream.input_tile)goto bad;
     if(!buffer){buffer=malloc(sizeof(*buffer));if(!buffer){failed++;goto bad;}}
     if(!frame.phase){frame.phase=1;frame.id=h.frame;frame.policy=policy;frame.quota=qi;frame.h=h;frame.received=0;frame.began=now();frame.first=frame.plan=frame.fill=0;memset(frame.seen,0,256);}
     if(frame.phase!=1||frame.id!=h.frame||frame.h.flags!=h.flags||frame.seen[tid])goto bad;
     frame.seen[tid]=1;memcpy(buffer->tiles[tid],data,768);for(unsigned y=0;y<16;y++)memcpy(buffer->rgb+(((tid/16)*16+y)*256+(tid%16)*16)*3,data+y*48,48);
     if(++frame.received==256){frame.fill=now()-frame.began;frame.phase=2;if(rte_mempool_get(jobs,(void**)&j)){failed++;frame.phase=0;}else{memset(j,0,sizeof(*j));j->type=(policy==11||policy==12)?50:1;submit(j);}}
    }else if(node==53&&source==1){if(rte_mempool_get(jobs,(void**)&j)){failed++;goto bad;}memset(j,0,sizeof(*j));j->h=h;j->bytes=dl;j->type=3;memcpy(j->data,data,dl);submit(j);}else goto bad;
    rte_pktmbuf_free(m);continue;
bad:invalid++;rte_pktmbuf_free(m);
   }
  }
  if(!stop&&count){struct rte_mbuf *m=pending[head];unsigned bytes=rte_pktmbuf_pkt_len(m);if(!eligible)eligible=now()+((bytes+24)*UINT64_C(8000000000)+rate-1)/rate;
   if(now()>=eligible){struct header *sent_header=rte_pktmbuf_mtod_offset(m,struct header*,14+40+8);unsigned policy=sent_header->flags>>4;unsigned is_stream=policy>=7&&policy!=11&&policy!=12;if(rte_eth_tx_burst(physical,0,&m,1)==1){if(is_stream)stream.retired++;head=(head+1)%512;count--;wire+=bytes+24;if(!frame.first)frame.first=now()-frame.began;eligible=0;}}}
  if(frame.phase==1&&now()-frame.began>UINT64_C(10000000000)){printf("INCOMPLETE frame=%u received=%u\n",ntohl(frame.id),frame.received);frame.phase=0;failed++;}
 }
 worker_stop=1;rte_eal_mp_wait_lcore();printf("RESULT node=%u processed=%lu failed=%lu invalid=%lu wire=%lu compute=%lu\n",node,processed,failed,invalid,wire,compute);dispatch_close(&dispatch);while(count){rte_pktmbuf_free(pending[head]);head=(head+1)%512;count--;}for(unsigned i=0;i<256;i++)if(frame.out[i])rte_pktmbuf_free(frame.out[i]);for(unsigned i=0;i<2;i++){rte_eth_dev_stop(ports[i]);rte_eth_dev_close(ports[i]);}for(unsigned i=0;i<64;i++){if(stream.ready[i])rte_mempool_put(jobs,stream.ready[i]);if(stream.out[i])rte_pktmbuf_free(stream.out[i]);}free(buffer);free(online.v);rte_mempool_free(jobs);rte_eal_cleanup();sv1_free(&model);return 0;
}
