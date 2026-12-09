/* Receiver DPU: raw tile UDP -> PCIe host GPU; STOP/COMPLETE -> sender DPU.
 * The same hardware eventdev dispatches both directions. No neural decoder. */
#include "pipeline_dispatch.h"
#include "r_socket_wire.h"
#include <rte_ethdev.h>
#include <rte_mbuf.h>
#include <rte_launch.h>
#include <rte_ip.h>
#include <rte_udp.h>
#include <arpa/inet.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <time.h>

struct job {struct rte_mbuf *packet;unsigned source,bad,terminal;};
static struct job jobs[128];
static struct tile_dispatch dispatch;
static _Atomic int stop;
static uint16_t source_ports[64];
static uint32_t sessions[64];
static uint8_t closed[64];
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void translate(struct job *j){
 struct rte_mbuf *m=j->packet;j->bad=1;j->terminal=0;
 if(rte_pktmbuf_linearize(m)||rte_pktmbuf_pkt_len(m)<74)return;
 uint8_t *p=rte_pktmbuf_mtod(m,uint8_t*);
 if(p[12]!=8||p[13]!=0)return;
 struct rte_ipv4_hdr *ip=(void*)(p+14);unsigned total=ntohs(ip->total_length);
 if(ip->version_ihl!=0x45||ip->next_proto_id!=17||total<60||total+14>rte_pktmbuf_pkt_len(m)||
    (ntohs(ip->fragment_offset)&0x3fff)||rte_ipv4_cksum(ip))return;
 struct rte_udp_hdr *u=(void*)(ip+1);struct r_image_header *h=(void*)(u+1);
 if(ntohs(u->dgram_len)!=total-20||(u->dgram_cksum&&rte_ipv4_udptcp_cksum_verify(ip,u)))return;
 unsigned frame=ntohl(h->frame);
 if(memcmp(h->magic,"TNIC",4)||h->version!=1||ntohs(h->header_bytes)!=32||frame>=64||!h->session||
    ntohs(h->task)!=1||ntohs(h->width)!=256||ntohs(h->height)!=256||ntohs(h->tile_width)!=16||
    ntohs(h->tile_height)!=16||ntohl(h->tile)>=256)return;
 if(j->source==0){
  if(h->kind!=1||total!=828||ntohs(h->payload_bytes)!=768||u->dst_port!=htons(23992)||
     ip->src_addr!=htonl(0xc6123501)||ip->dst_addr!=htonl(0xc6123502))return;
  if(sessions[frame]&&sessions[frame]!=h->session)return;
  sessions[frame]=h->session;source_ports[frame]=u->src_port;
  const uint8_t host[6]={2,0x53,0,0,0xb8,0x11},back[6]={2,0xdc,0,0,0x52,0xfe};
  memcpy(p,host,6);memcpy(p+6,back,6);
  ip->src_addr=htonl(0xc6123406);ip->dst_addr=htonl(0xc6123405);
  u->src_port=htons(23992);u->dst_port=htons(23993);
 }else{
  if((h->kind!=2&&h->kind!=3)||total!=60||h->payload_bytes||sessions[frame]!=h->session||closed[frame]||
     u->src_port!=htons(23993)||u->dst_port!=htons(23992)||ip->src_addr!=htonl(0xc6123405)||ip->dst_addr!=htonl(0xc6123406))return;
  const uint8_t remote[6]={2,0xdc,0,0,0x53,0},front[6]={2,0xdc,0,0,0x52,0};
  memcpy(p,remote,6);memcpy(p+6,front,6);
  ip->src_addr=htonl(0xc6123502);ip->dst_addr=htonl(0xc6123501);
  u->src_port=htons(23992);u->dst_port=source_ports[frame];closed[frame]=1;j->terminal=1;
 }
 ip->hdr_checksum=0;ip->hdr_checksum=rte_ipv4_cksum(ip);u->dgram_cksum=0;u->dgram_cksum=rte_ipv4_udptcp_cksum(ip,u);j->bad=0;
}
static int worker(void *arg){(void)arg;while(!stop){struct tile_task t;if(dispatch_take(&dispatch,1,&t)){rte_pause();continue;}translate(t.ptr);dispatch_complete(&dispatch,1,&t);}return 0;}
int main(int argc,char **argv){
 unsigned target=getenv("PAIR_FRAMES")?atoi(getenv("PAIR_FRAMES")):12;if(!target||target>64)return 2;
 if(rte_eal_init(argc,argv)<0)return 3;
 uint16_t physical,sdp;if(rte_lcore_count()!=2||rte_eth_dev_count_avail()!=2||
    rte_eth_dev_get_port_by_name("0002:02:00.0",&physical)||rte_eth_dev_get_port_by_name("0002:0f:00.3",&sdp))rte_exit(4,"relay ports/cores\n");
 struct rte_mempool *pool=rte_pktmbuf_pool_create("r_socket_relay",2047,0,0,RTE_MBUF_DEFAULT_BUF_SIZE,rte_socket_id());if(!pool)rte_exit(4,"relay pool\n");
 uint16_t ports[2]={physical,sdp};struct rte_eth_conf conf={0};
 for(unsigned i=0;i<2;i++){unsigned p=ports[i];if(rte_eth_dev_configure(p,1,1,&conf)||rte_eth_rx_queue_setup(p,0,256,rte_socket_id(),NULL,pool)||rte_eth_tx_queue_setup(p,0,256,rte_socket_id(),NULL)||rte_eth_dev_start(p))rte_exit(4,"relay port setup\n");}
 dispatch_init(&dispatch,1,1);unsigned core=rte_get_next_lcore(rte_lcore_id(),1,0);if(rte_eal_remote_launch(worker,NULL,core))rte_exit(4,"relay worker\n");
 struct job *free_jobs[128];unsigned free_n=128;for(unsigned i=0;i<128;i++)free_jobs[i]=jobs+i;
 unsigned flight=0,terminal=0;uint64_t tiles=0,background=0,deadline=now()+((uint64_t)target*65+60)*UINT64_C(1000000000);
 setvbuf(stdout,NULL,_IONBF,0);puts("READY r_socket PCIe relay");
 uint64_t drain_until=0;
 while(terminal<target||flight||!drain_until||now()<drain_until){
  struct job *j;
  while(!dispatch_done(&dispatch,(void**)&j)){
   flight--;
   if(j->bad){rte_pktmbuf_free(j->packet);background++;}
   else{uint16_t output=ports[1-j->source];if(rte_eth_tx_burst(output,0,&j->packet,1)!=1)rte_exit(5,"relay TX failure\n");if(j->terminal){terminal++;if(terminal==target)drain_until=now()+UINT64_C(1000000000);}else {tiles++;if(terminal==target)drain_until=now()+UINT64_C(1000000000);}}
   free_jobs[free_n++]=j;
  }
  for(unsigned source=0;source<2;source++){
   struct rte_mbuf *batch[32];unsigned n=rte_eth_rx_burst(ports[source],0,batch,free_n<32?free_n:32);
   for(unsigned k=0;k<n;k++){
    j=free_jobs[--free_n];j->packet=batch[k];j->source=source;
    if(dispatch_submit(&dispatch,j))rte_exit(5,"relay event enqueue\n");flight++;
   }
  }
  if(now()>deadline)rte_exit(5,"relay deadline\n");
 }
 stop=1;rte_eal_mp_wait_lcore();dispatch_close(&dispatch);
 for(unsigned i=0;i<2;i++){rte_eth_dev_stop(ports[i]);rte_eth_dev_close(ports[i]);}
 rte_mempool_free(pool);if(rte_eal_cleanup())return 6;
 printf("{\"complete\":true,\"tiles\":%lu,\"terminal_controls\":%u,\"background\":%lu}\n",tiles,terminal,background);return 0;
}
