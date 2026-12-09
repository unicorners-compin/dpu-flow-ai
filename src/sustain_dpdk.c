/* Fixed RGB tiles, native BNN arrival scoring and reverse-link stop/credit.
 * Independent pilot binary: historical codec services remain unchanged. */
#include "sv1_model.h"
#include <arpa/inet.h>
#include <endian.h>
#include <math.h>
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
_Static_assert(sizeof(struct header)==32,"header size");
struct job {struct header h;unsigned worker,kind;uint64_t issued,compute;float score;uint8_t rgb[768];};
static struct sv1_model model;
static struct tile_dispatch dispatch;
static struct rte_mempool *packets,*jobs;
static uint16_t sdp,physical;
static unsigned node,workers=16;
static struct rte_ether_addr front,remote,back,host;
static _Atomic int stop,worker_stop;
static uint64_t rate=100000000,eligible,flight,processed,invalid,failed,wire,reverse_wire,compute,wait_ns,worker_count[17];
#define FRAME_SLOTS 8
struct frame {uint32_t id;unsigned active,stopped,window,credit,received,scored,submitted,plan_len,sent,pending,got_fin,final_count;uint64_t began,first,stop_ns;uint8_t seen[256],planned[256],rgb[256][768];float scores[256];uint16_t order[256];};
static struct frame frames[FRAME_SLOTS],*current;
#define sel (*current)
static uint64_t started,completed,input_tiles,scored_tiles,data_tiles,frame_highwater,flight_highwater;
static struct frame *lookup(uint32_t id){for(unsigned i=0;i<FRAME_SLOTS;i++)if(frames[i].active&&frames[i].id==id)return frames+i;return NULL;}
static unsigned active_frames(void){unsigned n=0;for(unsigned i=0;i<FRAME_SLOTS;i++)n+=frames[i].active;return n;}
static struct frame *admit(struct header *h){
 for(unsigned i=0;i<FRAME_SLOTS;i++)if(!frames[i].active){struct frame *f=frames+i;memset(f,0,sizeof(*f));f->active=1;f->id=h->frame;f->window=h->flags?256:0;f->credit=ntohs(h->reserved);f->began=0;
  if(!f->window){f->plan_len=256;for(unsigned j=0;j<256;j++)f->order[j]=j;}
  started++;unsigned n=active_frames();if(n>frame_highwater)frame_highwater=n;return f;
 }return NULL;
}
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void halt(int sig){(void)sig;stop=1;}
static uint32_t crc32_bytes(const uint8_t *p,unsigned n){uint32_t c=~0u;while(n--){c^=*p++;for(unsigned k=0;k<8;k++)c=(c>>1)^((0u-(c&1))&0xedb88320u);}return ~c;}
static uint32_t ip4(unsigned third,unsigned last){char s[40];snprintf(s,sizeof(s),"198.18.%u.%u",third,last);struct in_addr a;inet_pton(AF_INET,s,&a);return a.s_addr;}
static void ip6(unsigned n,uint8_t *out){char s[40];snprintf(s,sizeof(s),"fd00:24::%u",n);inet_pton(AF_INET6,s,out);}
static struct rte_ether_addr mac(const char *s){struct rte_ether_addr a;unsigned q[6];if(sscanf(s,"%x:%x:%x:%x:%x:%x",q,q+1,q+2,q+3,q+4,q+5)!=6)rte_exit(1,"bad MAC\n");for(unsigned i=0;i<6;i++)a.addr_bytes[i]=(uint8_t)q[i];return a;}
static struct rte_mbuf *packet(struct header h,const uint8_t *data,unsigned n,int phy){
 struct rte_mbuf *m=rte_pktmbuf_alloc(packets);if(!m)return NULL;
 unsigned ih=phy?40:20,len=14+ih+8+32+n;struct rte_ether_hdr *e=(void*)rte_pktmbuf_append(m,len);if(!e){rte_pktmbuf_free(m);return NULL;}
 e->src_addr=phy?front:back;e->dst_addr=phy?remote:host;
 struct rte_udp_hdr *u=(void*)((uint8_t*)(e+1)+ih);u->src_port=htons(9030);u->dst_port=htons(phy?9030:9032);u->dgram_len=htons(8+32+n);u->dgram_cksum=0;
 h.length=htons(n);h.crc=htonl(crc32_bytes(data,n));memcpy(u+1,&h,32);if(n)memcpy((uint8_t*)(u+1)+32,data,n);
 if(phy){e->ether_type=htons(RTE_ETHER_TYPE_IPV6);struct rte_ipv6_hdr *ip=(void*)(e+1);memset(ip,0,40);ip->vtc_flow=htonl(6u<<28);ip->payload_len=htons(8+32+n);ip->proto=17;ip->hop_limits=64;ip6(node,ip->src_addr);ip6(105-node,ip->dst_addr);u->dgram_cksum=rte_ipv6_udptcp_cksum(ip,u);}
 else{e->ether_type=htons(RTE_ETHER_TYPE_IPV4);struct rte_ipv4_hdr *ip=(void*)(e+1);memset(ip,0,20);ip->version_ihl=0x45;ip->total_length=htons(len-14);ip->time_to_live=64;ip->next_proto_id=17;ip->src_addr=ip4(node,2);ip->dst_addr=ip4(node,1);ip->hdr_checksum=rte_ipv4_cksum(ip);u->dgram_cksum=rte_ipv4_udptcp_cksum(ip,u);}
 return m;
}
static int send_packet(struct rte_mbuf *m,int phy){if(!m){failed++;return 0;}unsigned bytes=rte_pktmbuf_pkt_len(m);if(rte_eth_tx_burst(phy?physical:sdp,0,&m,1)!=1){failed++;rte_pktmbuf_free(m);return 0;}if(phy){if(node==52)wire+=bytes+24;else reverse_wire+=bytes+24;}return 1;}
static int worker(void *arg){
 unsigned port=(unsigned)(uintptr_t)arg;
 while(!worker_stop){struct tile_task t;if(dispatch_take(&dispatch,port,&t)){rte_pause();continue;}struct job *j=t.ptr;uint64_t began=now();j->worker=port;
  if(node==52&&j->kind==257){
   unsigned sum=0;for(unsigned y=0;y<16;y++)for(unsigned x=0;x<16;x++)for(unsigned c=0;c<3;c++){unsigned q=(y*16+x)*3+c;if(x)sum+=abs((int)j->rgb[q]-(int)j->rgb[q-3]);if(y)sum+=abs((int)j->rgb[q]-(int)j->rgb[q-48]);}j->score=(float)sum;
  }else if(node==52){float h[1024],g[2];uint8_t base[3];sv1_analyze(&model,j->rgb,base,h);sv1_local_score(&model,h,base,ntohs(j->h.tile),g);j->score=g[0];}
  j->compute=now()-began;j->issued=began-j->issued;dispatch_complete(&dispatch,port,&t);
 }return 0;
}
static void submit(struct job *j){j->issued=now();flight++;if(flight>flight_highwater)flight_highwater=flight;if(dispatch_submit(&dispatch,j)){flight--;failed++;rte_mempool_put(jobs,j);}}
static void finish(struct job *j){
 flight--;processed++;worker_count[j->worker]++;compute+=j->compute;wait_ns+=j->issued;
 current=lookup(j->h.frame);if(!current||!sel.pending){failed++;stop=1;rte_mempool_put(jobs,j);return;}sel.pending--;
 if(node==52){if(!isfinite(j->score)){failed++;stop=1;}else{sel.scores[ntohs(j->h.tile)]=j->score;sel.scored++;scored_tiles++;}}
 else send_packet(packet(j->h,j->rgb,768,0),0);
 rte_mempool_put(jobs,j);
}
static void choose(unsigned begin,unsigned end,unsigned n){
 for(unsigned k=0;k<n;k++){unsigned best=256;for(unsigned i=begin;i<end;i++)if(!sel.planned[i]&&(best==256||sel.scores[i]>sel.scores[best]))best=i;
  if(best==256){failed++;stop=1;return;}sel.planned[best]=1;sel.order[sel.plan_len++]=best;
 }
}
static void schedule(void){
 if(node!=52||!sel.active||sel.stopped||!sel.window||sel.received!=256)return;
 for(unsigned k=0;k<32&&sel.submitted<256&&flight<256;k++){
  unsigned i=sel.submitted++;struct job *j;if(rte_mempool_get(jobs,(void**)&j)){failed++;stop=1;return;}
  memset(j,0,sizeof(*j));j->kind=256;j->h.frame=sel.id;j->h.tile=htons(i);memcpy(j->rgb,sel.rgb[i],768);sel.pending++;submit(j);
 }
 if(sel.scored==256&&!sel.plan_len)choose(0,256,256);
}
static void transmit(void){
 if(node!=52||!sel.active||sel.stopped||sel.sent>=sel.credit||sel.sent>=sel.plan_len)return;
 unsigned tid=sel.order[sel.sent];if(!sel.seen[tid])return;
 if(now()<eligible)return;
 struct header h={.magic={'S','E','L','2'},.frame=sel.id,.model=htobe64(model.id),.seq=htons(sel.sent),.count=htons(1),.tile=htons(tid),.mode=2,.flags=sel.window?1:0,.reserved=htons(sel.credit)};
 if(send_packet(packet(h,sel.rgb[tid],768,1),1)){sel.sent++;data_tiles++;if(!sel.first)sel.first=now()-sel.began;eligible=now()+(UINT64_C(886)*8000000000+rate-1)/rate;}
}
static void retire(void){
 if(!sel.active||sel.pending)return;
 if(node==52&&sel.stopped&&sel.received==256){
  struct header h={.magic={'S','E','L','2'},.frame=sel.id,.model=htobe64(model.id),.seq=htons(sel.sent),.mode=253};
  if(send_packet(packet(h,NULL,0,1),1)){completed++;sel.active=0;}
 }else if(node==53&&sel.got_fin&&sel.received==sel.final_count){
  struct header h={.magic={'S','E','L','2'},.frame=sel.id,.model=htobe64(model.id),.seq=htons(sel.final_count),.mode=253};
  if(send_packet(packet(h,NULL,0,0),0)){completed++;sel.active=0;}
 }
}
static int control(struct rte_mbuf *m,struct rte_ether_hdr *e,struct rte_ipv4_hdr *ip,struct rte_udp_hdr *u,unsigned bytes){
 if(bytes!=16)return 0;uint32_t values[3];memcpy(values,(uint8_t*)(u+1)+4,12);unsigned a=ntohl(values[0]),b=ntohl(values[1]),c=ntohl(values[2]);
 if(!memcmp(u+1,"SECF",4)){if(flight||active_frames()||a<100000||a>1000000000)return 0;rate=a;eligible=0;}
 else if(memcmp(u+1,"SEST",4))return 0;
 (void)b;(void)c;unsigned active=0;for(unsigned i=1;i<=workers;i++)if(worker_count[i])active++;
 struct rte_eth_stats ps={0};rte_eth_stats_get(physical,&ps);char body[1800];
 int n=snprintf(body,sizeof(body),"{\"node\":%u,\"model_id\":\"%016lx\",\"workers\":%u,\"active_workers\":%u,\"rate\":%lu,\"active_frames\":%u,\"frame_highwater\":%lu,\"flight_highwater\":%lu,\"inflight\":%lu,\"processed\":%lu,\"invalid\":%lu,\"failed\":%lu,\"wire_bytes\":%lu,\"reverse_wire_bytes\":%lu,\"compute_ns\":%lu,\"queue_ns\":%lu,\"started\":%lu,\"completed\":%lu,\"input_tiles\":%lu,\"scored_tiles\":%lu,\"data_tiles\":%lu,\"phy_tx_packets\":%lu,\"phy_tx_bytes\":%lu,\"phy_rx_packets\":%lu,\"phy_rx_bytes\":%lu,\"phy_missed\":%lu,\"phy_errors\":%lu}",node,model.id,workers,active,rate,active_frames(),frame_highwater,flight_highwater,flight,processed,invalid,failed,wire,reverse_wire,compute,wait_ns,started,completed,input_tiles,scored_tiles,data_tiles,ps.opackets,ps.obytes,ps.ipackets,ps.ibytes,ps.imissed,ps.ierrors+ps.oerrors);
 if(n<16||(unsigned)n>=sizeof(body)||!rte_pktmbuf_append(m,n-bytes))return 0;memcpy(u+1,body,n);
 struct rte_ether_addr ma=e->src_addr;e->src_addr=e->dst_addr;e->dst_addr=ma;uint32_t ia=ip->src_addr;ip->src_addr=ip->dst_addr;ip->dst_addr=ia;uint16_t po=u->src_port;u->src_port=u->dst_port;u->dst_port=po;
 ip->total_length=htons(28+n);u->dgram_len=htons(8+n);ip->hdr_checksum=0;ip->hdr_checksum=rte_ipv4_cksum(ip);u->dgram_cksum=0;send_packet(m,0);return 1;
}
int main(int argc,char **argv){
 const char *ns=getenv("TILE_NODE"),*ms=getenv("TILE_MODEL"),*hm=getenv("TILE_HOST_MAC");if(!ns||!ms||!hm)return 2;node=atoi(ns);if(node!=52&&node!=53)return 2;
 if(sv1_load(&model,ms))return 3;if(rte_eal_init(argc,argv)<0)return 4;
 if(rte_eth_dev_count_avail()!=2||rte_lcore_count()!=workers+1||rte_eth_dev_get_port_by_name("0002:0f:00.2",&sdp)||rte_eth_dev_get_port_by_name("0002:02:00.0",&physical))rte_exit(1,"unexpected ports or cores\n");
 char s[40];snprintf(s,sizeof(s),"02:dc:00:00:%u:00",node);front=mac(s);snprintf(s,sizeof(s),"02:dc:00:00:%u:00",105-node);remote=mac(s);snprintf(s,sizeof(s),"02:dc:00:00:%u:fe",node);back=mac(s);host=mac(hm);
 packets=rte_pktmbuf_pool_create("selection_packets",8191,256,0,RTE_MBUF_DEFAULT_BUF_SIZE,rte_socket_id());jobs=rte_mempool_create("selection_jobs",511,sizeof(struct job),0,0,NULL,NULL,NULL,NULL,rte_socket_id(),0);if(!packets||!jobs)rte_exit(1,"pool failure\n");dispatch_init(&dispatch,workers,1);
 uint16_t ports[2]={sdp,physical};for(unsigned i=0;i<2;i++){uint16_t p=ports[i];struct rte_eth_conf c={0};if(rte_eth_dev_configure(p,1,1,&c)||rte_eth_rx_queue_setup(p,0,1024,rte_eth_dev_socket_id(p),NULL,packets)||rte_eth_tx_queue_setup(p,0,1024,rte_eth_dev_socket_id(p),NULL))rte_exit(1,"port setup\n");if(p==physical&&rte_eth_dev_default_mac_addr_set(p,&front))rte_exit(1,"MAC\n");if(rte_eth_dev_start(p))rte_exit(1,"start\n");if(p==physical){int rc=rte_eth_fec_set(p,RTE_ETH_FEC_MODE_CAPA_MASK(NOFEC));if(rc<0&&rc!=-ENOTSUP)rte_exit(1,"FEC\n");}rte_eth_promiscuous_enable(p);}
 signal(SIGINT,halt);signal(SIGTERM,halt);setvbuf(stdout,NULL,_IONBF,0);unsigned core,p=0;RTE_LCORE_FOREACH_WORKER(core)if(rte_eal_remote_launch(worker,(void*)(uintptr_t)++p,core))rte_exit(1,"worker launch\n");printf("READY sustained node=%u workers=%u model=%016lx\n",node,workers,model.id);
 while(!stop||flight){
  struct job *j;for(unsigned k=0;k<64&&!dispatch_done(&dispatch,(void**)&j);k++)finish(j);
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
     if(source!=1||rte_pktmbuf_pkt_len(m)<62)goto bad;struct rte_ipv6_hdr *ip=(void*)(e+1);uint8_t sip[16],dip[16];ip6(105-node,sip);ip6(node,dip);
     unsigned len=ntohs(ip->payload_len);if((ntohl(ip->vtc_flow)>>28)!=6||ip->proto!=17||len<8||len+54>rte_pktmbuf_pkt_len(m)||memcmp(ip->src_addr,sip,16)||memcmp(ip->dst_addr,dip,16))goto bad;
     u=(void*)(ip+1);if(ntohs(u->dgram_len)!=len||!u->dgram_cksum||rte_ipv6_udptcp_cksum_verify(ip,u))goto bad;bytes=len-8;
    }else goto bad;
    if(u->dst_port!=htons(9030)||bytes<32)goto bad;struct header h;memcpy(&h,u+1,32);unsigned tid=ntohs(h.tile),dl=ntohs(h.length);uint8_t *data=(uint8_t*)(u+1)+32;
    if(memcmp(h.magic,"SEL2",4)||be64toh(h.model)!=model.id||bytes!=32+dl||ntohl(h.crc)!=crc32_bytes(data,dl))goto bad;
    current=lookup(h.frame);
    if(!current&&h.mode==2&&dl==768&&h.flags<=1&&(ntohs(h.reserved)==32||ntohs(h.reserved)==256)){
     current=admit(&h);if(current)sel.began=now();
    }
    if(!current)goto bad;
    if(h.mode==253){if(node!=53||source!=1||dl||ntohs(h.seq)>256)goto bad;sel.got_fin=1;sel.final_count=ntohs(h.seq);rte_pktmbuf_free(m);continue;}
    if(h.mode==254){
     if(dl||h.flags>1||ntohs(h.count)>256)goto bad;
     if(node==53&&source==0){send_packet(packet(h,NULL,0,1),1);if(h.flags)sel.stopped=1;}
     else if(node==52&&source==1){if(h.flags){sel.stopped=1;if(!sel.stop_ns)sel.stop_ns=now()-sel.began;}else if(!sel.stopped&&ntohs(h.count)>sel.credit)sel.credit=ntohs(h.count);}
     else goto bad;
     rte_pktmbuf_free(m);continue;
    }
    if(h.mode!=2||dl!=768||tid>=256||ntohs(h.seq)>=256||ntohs(h.count)!=1)goto bad;
    if(node==52&&source==0){if(sel.seen[tid])goto bad;sel.seen[tid]=1;sel.received++;input_tiles++;memcpy(sel.rgb[tid],data,768);
     if(sel.received%64==0){struct header ack={.magic={'S','E','L','2'},.frame=sel.id,.model=htobe64(model.id),.seq=htons(sel.received),.mode=252};send_packet(packet(ack,NULL,0,0),0);}
}
    else if(node==53&&source==1){if(sel.seen[tid])goto bad;sel.seen[tid]=1;sel.received++;input_tiles++;if(rte_mempool_get(jobs,(void**)&j)){failed++;goto bad;}memset(j,0,sizeof(*j));j->h=h;memcpy(j->rgb,data,768);sel.pending++;submit(j);}
    else goto bad;
    rte_pktmbuf_free(m);continue;
bad:invalid++;rte_pktmbuf_free(m);
   }
  }
  if(!stop){static unsigned turn;for(unsigned i=0;i<FRAME_SLOTS;i++){current=frames+((turn+i)%FRAME_SLOTS);schedule();transmit();retire();}turn=(turn+1)%FRAME_SLOTS;}
 }
 worker_stop=1;rte_eal_mp_wait_lcore();printf("RESULT node=%u processed=%lu failed=%lu invalid=%lu wire=%lu reverse=%lu\n",node,processed,failed,invalid,wire,reverse_wire);dispatch_close(&dispatch);for(unsigned i=0;i<2;i++){rte_eth_dev_stop(ports[i]);rte_eth_dev_close(ports[i]);}rte_mempool_free(jobs);rte_eal_cleanup();sv1_free(&model);return 0;
}
