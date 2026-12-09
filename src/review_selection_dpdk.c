/* Fixed RGB tiles, native BNN arrival scoring and reverse-link stop/credit.
 * Independent pilot binary: historical codec services remain unchanged. */
#include "sv1_model.h"
#include "scorer_compact.h"
#ifdef SCORER_FAMILIES
#include "scorer_family.h"
static struct family_model family_models[12];
#endif
#include "review_service.h"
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
#include "pipeline_dispatch.h"

struct __attribute__((packed)) header {char magic[4];uint32_t frame;uint64_t model;uint16_t seq,count;uint32_t crc;uint16_t tile;uint8_t mode,flags;uint16_t length,reserved;};
_Static_assert(sizeof(struct header)==32,"header size");
struct job {struct header h;unsigned worker,kind;uint64_t issued,compute,a_ns,b_ns,stage_ready,stage_wait;float score;uint8_t rgb[768];};
static struct sv1_model model;
static struct tile_dispatch dispatch;
static struct rte_mempool *packets,*jobs;
static uint16_t sdp,physical;
static unsigned is_sender, host_last=1, dpu_last=2;
static unsigned node,workers=16,scorer_variant,first_workers,collector_frame=1,state_stride;
static uint8_t *activation_states;
static uint64_t stage_a_ns,stage_b_ns,stage_queue_ns;
static uint64_t background_phy_rx,application_phy_rx,background_sdp_rx;
static struct rte_ether_addr front,remote,back,host;
static _Atomic int stop,worker_stop;
static unsigned policy, random_seed=3101, trace_id;
static uint64_t phase_ns;
static struct review_trace traces[5];
static uint64_t rate=100000000,eligible,flight,processed,invalid,failed,wire,reverse_wire,compute,wait_ns,worker_count[17];
static struct {uint32_t id;unsigned active,stopped,window,credit,received,scored,analyzed,round_end,round_ready,plan_len,sent,first_target;uint64_t began,first,stop_ns,first_rx,last_rx,ready_ns[16],tx_ns[256],eligible_ns[256];uint8_t seen[256],planned[256],rgb[256][768];float scores[256];uint16_t order[256];} sel;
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
 else{e->ether_type=htons(RTE_ETHER_TYPE_IPV4);struct rte_ipv4_hdr *ip=(void*)(e+1);memset(ip,0,20);ip->version_ihl=0x45;ip->total_length=htons(len-14);ip->time_to_live=64;ip->next_proto_id=17;ip->src_addr=ip4(node,dpu_last);ip->dst_addr=ip4(node,host_last);ip->hdr_checksum=rte_ipv4_cksum(ip);u->dgram_cksum=rte_ipv4_udptcp_cksum(ip,u);}
 return m;
}
static int send_packet(struct rte_mbuf *m,int phy){if(!m){failed++;return 0;}unsigned bytes=rte_pktmbuf_pkt_len(m);if(rte_eth_tx_burst(phy?physical:sdp,0,&m,1)!=1){failed++;rte_pktmbuf_free(m);return 0;}if(phy){if(is_sender)wire+=bytes+24;else reverse_wire+=bytes+24;}return 1;}
static void analyze_job(struct job *j,uint8_t *base,void *h){
#ifdef SCORER_FAMILIES
 (void)base;(void)h;j->score=family_score(&family_models[(random_seed-1)%12],j->rgb,ntohs(j->h.tile));
#else
 if(scorer_variant==3)scorer_direct_bits(&model,j->rgb,base,h);else scorer_direct_f32(&model,j->rgb,base,h);
#endif
}
static void head_job(struct job *j,uint8_t *base,void *h){float g[2];
#ifdef SCORER_FAMILIES
 (void)j;(void)base;(void)h;(void)g;
#else
 if(scorer_variant==3)scorer_head_bits(&model,h,base,ntohs(j->h.tile),g);else sv1_local_score(&model,h,base,ntohs(j->h.tile),g);j->score=g[0];
#endif
}
static int worker(void *arg){
 unsigned port=(unsigned)(uintptr_t)arg;
 while(!worker_stop){struct tile_task t;if(dispatch_take(&dispatch,port,&t)){rte_pause();continue;}struct job *j=t.ptr;uint64_t began=now();j->worker=port;
  if(is_sender){
   if(first_workers){uint8_t *state=activation_states+ntohs(j->h.tile)*state_stride;
    if(port<=first_workers){analyze_job(j,state,state+128);j->a_ns=now()-began;j->issued=began-j->issued;j->stage_ready=now();dispatch_stage(&dispatch,port,&t);continue;}
    j->stage_wait=began-j->stage_ready;head_job(j,state,state+128);j->b_ns=now()-began;j->issued+=j->stage_wait;
   }else{uint8_t base[3];union {float f[1024];uint64_t b[16];} storage;void *h=scorer_variant==3?(void*)storage.b:(void*)storage.f;
    analyze_job(j,base,h);uint64_t mid=now();head_job(j,base,h);j->a_ns=mid-began;j->b_ns=now()-mid;j->issued=began-j->issued;
   }
   j->compute=j->a_ns+j->b_ns;
  }else{j->compute=0;j->issued=began-j->issued;}
  dispatch_complete(&dispatch,port,&t);
 }return 0;
}
static void submit(struct job *j){j->issued=now();flight++;if(dispatch_submit(&dispatch,j)){flight--;failed++;rte_mempool_put(jobs,j);}}
static void finish(struct job *j){
 flight--;processed++;worker_count[j->worker]++;compute+=j->compute;wait_ns+=j->issued;stage_a_ns+=j->a_ns;stage_b_ns+=j->b_ns;stage_queue_ns+=j->stage_wait;
 if(is_sender){if(j->h.frame!=sel.id||!isfinite(j->score)){failed++;}else{sel.scores[ntohs(j->h.tile)]=j->score;sel.scored++;}}
 else send_packet(packet(j->h,j->rgb,768,0),0);
 rte_mempool_put(jobs,j);
}
static void choose(unsigned begin,unsigned end,unsigned n){
 for(unsigned k=0;k<n;k++){unsigned best=256;for(unsigned i=begin;i<end;i++)if(!sel.planned[i]&&(best==256||sel.scores[i]>sel.scores[best]))best=i;
  if(best==256){failed++;stop=1;return;}sel.planned[best]=1;sel.order[sel.plan_len++]=best;
 }
}
static void schedule(void){
 if(!is_sender||!sel.active||sel.stopped||sel.window<16)return;
 if(collector_frame&&sel.received<256)return;
 if(policy==3)return;
 if(policy&&sel.plan_len==0){
  for(unsigned i=0;i<256;i++)sel.order[i]=i;
  if(policy==2){uint32_t state=random_seed;
   for(unsigned base=0;base<256;base+=sel.window)for(unsigned i=sel.window-1;i>0;i--){state^=state<<13;state^=state>>17;state^=state<<5;unsigned j=base+state%(i+1),v=sel.order[base+i];sel.order[base+i]=sel.order[j];sel.order[j]=v;}
  }
  sel.plan_len=256;for(unsigned z=0;z<256/sel.window;z++)sel.ready_ns[z]=now()-sel.began;return;
 }
 if(policy)return;
 if(sel.round_ready&&sel.scored==sel.round_end){
  unsigned size=sel.round_end-sel.analyzed;choose(sel.analyzed,sel.round_end,size);
  sel.ready_ns[(sel.round_end-1)/sel.window]=now()-sel.began;
  sel.analyzed=sel.round_end;sel.first_target=sel.plan_len;sel.round_ready=0;

 }
 if(!sel.round_ready&&sel.analyzed<256){
  unsigned end=sel.analyzed+(sel.window>=256?256:sel.window);
  for(unsigned i=sel.analyzed;i<end;i++)if(!sel.seen[i])return;
  sel.round_ready=1;sel.round_end=end;
  for(unsigned i=sel.analyzed;i<end;i++){struct job *j;if(rte_mempool_get(jobs,(void**)&j)){failed++;stop=1;return;}memset(j,0,sizeof(*j));j->kind=sel.window;j->h.frame=sel.id;j->h.tile=htons(i);memcpy(j->rgb,sel.rgb[i],768);submit(j);}
 }
}
static void transmit(void){
 if(!is_sender||!sel.active||sel.stopped||sel.sent>=sel.credit||sel.sent>=sel.plan_len)return;
 unsigned tid=sel.order[sel.sent];if(!sel.seen[tid])return;
 if(!eligible){uint64_t t=now();eligible=trace_id?sel.began+review_service_end(&traces[trace_id],t-sel.began+phase_ns,7088)-phase_ns:t+(UINT64_C(886)*8000000000+rate-1)/rate;sel.eligible_ns[sel.sent]=eligible-sel.began;}
 if(now()<eligible)return;
 struct header h={.magic={'S','E','L','1'},.frame=sel.id,.model=htobe64(model.id),.seq=htons(sel.sent),.count=htons(1),.tile=htons(tid),.mode=2};
 if(send_packet(packet(h,sel.rgb[tid],768,1),1)){sel.tx_ns[sel.sent]=now()-sel.began;sel.sent++;if(!sel.first)sel.first=now()-sel.began;eligible=0;}
}
static int control(struct rte_mbuf *m,struct rte_ether_hdr *e,struct rte_ipv4_hdr *ip,struct rte_udp_hdr *u,unsigned bytes){
 if(bytes!=16)return 0;uint32_t values[3];memcpy(values,(uint8_t*)(u+1)+4,12);unsigned a=ntohl(values[0]),b=ntohl(values[1]),c=ntohl(values[2]);
 if(!memcmp(u+1,"SECF",4)){if(flight||(sel.active&&!sel.stopped&&sel.sent<256&&is_sender)||a<100000||a>1000000000)return 0;rate=a;}


 else if(!memcmp(u+1,"SESD",4)){if(flight||(sel.active&&!sel.stopped&&sel.sent<256&&is_sender)||!a)return 0;random_seed=a;}
 else if(!memcmp(u+1,"SETR",4)){if(flight||(sel.active&&!sel.stopped&&sel.sent<256&&is_sender)||a>4||(a&&!traces[a].n))return 0;trace_id=a;phase_ns=(uint64_t)b*1000;}
 else if(!memcmp(u+1,"SEBG",4)){
  unsigned w=b&0xffff,p=b>>16;
  if(flight||(sel.active&&!sel.stopped&&sel.sent<256&&is_sender)||(w!=16&&w!=64&&w!=256)||p>3||c>256)return 0;
  memset(&sel,0,sizeof(sel));sel.id=htonl(a);sel.active=1;sel.window=w;policy=p;sel.credit=c;sel.began=now();eligible=0;
 }else if(memcmp(u+1,"SEST",4))return 0;
 unsigned active=0;for(unsigned i=1;i<=workers;i++)if(worker_count[i])active++;
 struct rte_eth_stats ps={0};rte_eth_stats_get(physical,&ps);char body[3000];
 int n=snprintf(body,sizeof(body),"{\"node\":%u,\"scorer_variant\":%u,\"model_id\":\"%016lx\",\"workers\":%u,\"active_workers\":%u,\"rate\":%lu,\"frame\":%u,\"window\":%u,\"credit\":%u,\"received\":%u,\"scored\":%u,\"sent\":%u,\"stopped\":%u,\"inflight\":%lu,\"processed\":%lu,\"invalid\":%lu,\"failed\":%lu,\"wire_bytes\":%lu,\"reverse_wire_bytes\":%lu,\"compute_ns\":%lu,\"queue_ns\":%lu,\"first_tx_ns\":%lu,\"stop_ns\":%lu,\"phy_tx_packets\":%lu,\"phy_tx_bytes\":%lu,\"phy_rx_packets\":%lu,\"phy_rx_bytes\":%lu,\"phy_missed\":%lu,\"phy_errors\":%lu}",node,scorer_variant,model.id,workers,active,rate,ntohl(sel.id),sel.window,sel.credit,sel.received,sel.scored,sel.sent,sel.stopped,flight,processed,invalid,failed,wire,reverse_wire,compute,wait_ns,sel.first,sel.stop_ns,ps.opackets,ps.obytes,ps.ipackets,ps.ibytes,ps.imissed,ps.ierrors+ps.oerrors);
 if(n<16||(unsigned)n>=sizeof(body))return 0;
 unsigned activation_bytes=scorer_variant==3?128:4096;
#ifdef SCORER_FAMILIES
 activation_bytes=family_models[(random_seed-1)%12].kind==2?128:4096;
#endif
 n--;n+=snprintf(body+n,sizeof(body)-n,",\"first_workers\":%u,\"collector_frame\":%u,\"activation_bytes\":%u,\"state_stride_bytes\":%u,\"stage_a_ns\":%lu,\"stage_b_ns\":%lu,\"stage_queue_ns\":%lu,\"first_rx_ns\":%lu,\"last_rx_ns\":%lu,\"window_ready_ns\":[",first_workers,collector_frame,activation_bytes,first_workers?state_stride:0,stage_a_ns,stage_b_ns,stage_queue_ns,sel.first_rx,sel.last_rx);
 for(unsigned z=0;z<16;z++)n+=snprintf(body+n,sizeof(body)-n,"%s%lu",z?",":"",sel.ready_ns[z]);
 n+=snprintf(body+n,sizeof(body)-n,"],\"policy\":%u,\"seed\":%u,\"trace_id\":%u,\"phase_ns\":%lu,\"epoch_ns\":%lu,\"tx_last_ns\":%lu}",policy,random_seed,trace_id,phase_ns,sel.began,sel.sent?sel.tx_ns[sel.sent-1]:0);
#ifdef SCORER_FAMILIES
 n--;n+=snprintf(body+n,sizeof(body)-n,",\"family_kind\":%d,\"family_seed\":%u,\"family_index\":%u}",family_models[(random_seed-1)%12].kind,2419+((random_seed-1)%12)/4,(random_seed-1)%12);
#endif
 n--;n+=snprintf(body+n,sizeof(body)-n,",\"background_phy_rx\":%lu,\"application_phy_rx\":%lu,\"background_sdp_rx\":%lu}",background_phy_rx,application_phy_rx,background_sdp_rx);
 if((unsigned)n>=sizeof(body)||!rte_pktmbuf_append(m,n-bytes))return 0;memcpy(u+1,body,n);
 struct rte_ether_addr ma=e->src_addr;e->src_addr=e->dst_addr;e->dst_addr=ma;uint32_t ia=ip->src_addr;ip->src_addr=ip->dst_addr;ip->dst_addr=ia;uint16_t po=u->src_port;u->src_port=u->dst_port;u->dst_port=po;
 ip->total_length=htons(28+n);u->dgram_len=htons(8+n);ip->hdr_checksum=0;ip->hdr_checksum=rte_ipv4_cksum(ip);u->dgram_cksum=0;send_packet(m,0);return 1;
}
int main(int argc,char **argv){
 const char *ns=getenv("TILE_NODE"),*ms=getenv("TILE_MODEL"),*hm=getenv("TILE_HOST_MAC");if(!ns||!ms||!hm)return 2;node=atoi(ns);if(node!=52&&node!=53)return 2;
 const char *role=getenv("TILE_ROLE");if(role&&strcmp(role,"sender")&&strcmp(role,"receiver"))return 2;is_sender=role?!strcmp(role,"sender"):node==52;
 host_last=getenv("TILE_HOST_IP_LAST")?atoi(getenv("TILE_HOST_IP_LAST")):1;dpu_last=getenv("TILE_DPU_IP_LAST")?atoi(getenv("TILE_DPU_IP_LAST")):2;if(host_last>254||dpu_last>254)return 2;
 workers=atoi(getenv("TILE_WORKERS"));scorer_variant=getenv("PIPELINE_PACKED")&&atoi(getenv("PIPELINE_PACKED"))?3:1;
 first_workers=getenv("PIPELINE_FIRST")?atoi(getenv("PIPELINE_FIRST")):0;collector_frame=getenv("PIPELINE_COLLECTOR")?atoi(getenv("PIPELINE_COLLECTOR")):1;
 if(!is_sender)first_workers=0;if(workers<1||workers>16||first_workers>=workers||collector_frame>1)return 2;
 state_stride=(scorer_variant==3?128:4096)+128;if(first_workers){activation_states=aligned_alloc(128,state_stride*256);if(!activation_states)return 2;}
 const char *tracefile=getenv("REVIEW_TRACES");if(tracefile&&review_trace_load(tracefile,traces))return 9;
 if(sv1_load(&model,ms))return 3;if(rte_eal_init(argc,argv)<0)return 4;
#ifdef SCORER_FAMILIES
 if(first_workers)return 2;
 const char *family_dir=getenv("FAMILY_DIR"),*family_names[]={"fp32","int8","bnn","depthwise_int8"};if(!family_dir)return 2;
 for(unsigned i=0;i<12;i++){char path[1024];snprintf(path,sizeof(path),"%s/%s-s%u.bin",family_dir,family_names[i%4],2419+i/4);if(family_load(family_models+i,path))return 3;}
#endif
 const char *physical_name=getenv("TILE_PHYSICAL_PORT");unsigned physical_index=0;
 if(physical_name){if(!strcmp(physical_name,"eth1"))physical_index=1;else if(strcmp(physical_name,"eth0"))rte_exit(1,"unexpected physical port\n");}
 const char *physical_pci=physical_index?"0002:03:00.0":"0002:02:00.0";
 if(rte_eth_dev_count_avail()!=2||rte_lcore_count()!=workers+1||rte_eth_dev_get_port_by_name(getenv("TILE_SDP_PCI")?getenv("TILE_SDP_PCI"):"0002:0f:00.2",&sdp)||rte_eth_dev_get_port_by_name(physical_pci,&physical))rte_exit(1,"unexpected ports or cores\n");
 char s[40];snprintf(s,sizeof(s),"02:dc:00:00:%u:0%u",node,physical_index);front=mac(s);snprintf(s,sizeof(s),"02:dc:00:00:%u:0%u",105-node,physical_index);remote=mac(s);snprintf(s,sizeof(s),"02:dc:00:00:%u:fe",node);back=mac(s);host=mac(hm);
 packets=rte_pktmbuf_pool_create("selection_packets",8191,256,0,4096,rte_socket_id());jobs=rte_mempool_create("selection_jobs",511,sizeof(struct job),0,0,NULL,NULL,NULL,NULL,rte_socket_id(),0);if(!packets||!jobs)rte_exit(1,"pool failure\n");dispatch_init(&dispatch,workers,1);if(first_workers)dispatch_map(&dispatch,first_workers);
 uint16_t ports[2]={sdp,physical};for(unsigned i=0;i<2;i++){uint16_t p=ports[i];struct rte_eth_conf c={0};if(rte_eth_dev_configure(p,1,1,&c)||rte_eth_rx_queue_setup(p,0,1024,rte_eth_dev_socket_id(p),NULL,packets)||rte_eth_tx_queue_setup(p,0,1024,rte_eth_dev_socket_id(p),NULL))rte_exit(1,"port setup\n");if(p==physical&&rte_eth_dev_default_mac_addr_set(p,&front))rte_exit(1,"MAC\n");if(rte_eth_dev_start(p))rte_exit(1,"start\n");if(p==physical){int rc=rte_eth_fec_set(p,RTE_ETH_FEC_MODE_CAPA_MASK(NOFEC));if(rc<0&&rc!=-ENOTSUP)rte_exit(1,"FEC\n");}rte_eth_promiscuous_enable(p);}
 signal(SIGINT,halt);signal(SIGTERM,halt);setvbuf(stdout,NULL,_IONBF,0);unsigned core,p=0;RTE_LCORE_FOREACH_WORKER(core)if(rte_eal_remote_launch(worker,(void*)(uintptr_t)++p,core))rte_exit(1,"worker launch\n");printf("READY selection node=%u workers=%u model=%016lx\n",node,workers,model.id);
 while(!stop||flight){
  struct job *j;for(unsigned k=0;k<64&&!dispatch_done(&dispatch,(void**)&j);k++)finish(j);
  for(unsigned source=0;source<2&&!stop;source++){
   struct rte_mbuf *batch[32];unsigned n=rte_eth_rx_burst(ports[source],0,batch,32);
   for(unsigned k=0;k<n;k++){
    struct rte_mbuf *m=batch[k];if(rte_pktmbuf_linearize(m)||rte_pktmbuf_pkt_len(m)<42)goto bad;struct rte_ether_hdr *e=rte_pktmbuf_mtod(m,struct rte_ether_hdr*);struct rte_udp_hdr *u;unsigned bytes;
    if(source==0&&(!rte_is_same_ether_addr(&e->dst_addr,&back)||!rte_is_same_ether_addr(&e->src_addr,&host))){background_sdp_rx++;rte_pktmbuf_free(m);continue;}
    if(source==1&&(!rte_is_same_ether_addr(&e->dst_addr,&front)||!rte_is_same_ether_addr(&e->src_addr,&remote))){background_phy_rx++;rte_pktmbuf_free(m);continue;}
    if(e->ether_type==htons(RTE_ETHER_TYPE_IPV4)){
     struct rte_ipv4_hdr *ip=(void*)(e+1);unsigned len=ntohs(ip->total_length);
     if(source!=0||ip->version_ihl!=0x45||ip->next_proto_id!=17||len<28||len+14>rte_pktmbuf_pkt_len(m)||(ntohs(ip->fragment_offset)&0x3fff)||rte_ipv4_cksum(ip)||ip->src_addr!=ip4(node,host_last)||ip->dst_addr!=ip4(node,dpu_last))goto bad;
     u=(void*)(ip+1);if(ntohs(u->dgram_len)!=len-20||(u->dgram_cksum&&rte_ipv4_udptcp_cksum_verify(ip,u)))goto bad;bytes=len-28;
     if(u->dst_port==htons(9031)){if(control(m,e,ip,u,bytes))continue;goto bad;}
    }else if(e->ether_type==htons(RTE_ETHER_TYPE_IPV6)){
     if(source!=1||rte_pktmbuf_pkt_len(m)<62)goto bad;struct rte_ipv6_hdr *ip=(void*)(e+1);uint8_t sip[16],dip[16];ip6(105-node,sip);ip6(node,dip);
     unsigned len=ntohs(ip->payload_len);if((ntohl(ip->vtc_flow)>>28)!=6||ip->proto!=17||len<8||len+54>rte_pktmbuf_pkt_len(m)||memcmp(ip->src_addr,sip,16)||memcmp(ip->dst_addr,dip,16))goto bad;
     u=(void*)(ip+1);if(ntohs(u->dgram_len)!=len||!u->dgram_cksum||rte_ipv6_udptcp_cksum_verify(ip,u))goto bad;bytes=len-8;
    }else goto bad;
    if(u->dst_port!=htons(9030)||bytes<32)goto bad;struct header h;memcpy(&h,u+1,32);unsigned tid=ntohs(h.tile),dl=ntohs(h.length);uint8_t *data=(uint8_t*)(u+1)+32;
    if(memcmp(h.magic,"SEL1",4)||be64toh(h.model)!=model.id||bytes!=32+dl||ntohl(h.crc)!=crc32_bytes(data,dl)||h.frame!=sel.id||!sel.active)goto bad;
    if(h.mode==254){
     if(dl||h.flags>1||ntohs(h.count)>256)goto bad;
     if(!is_sender&&source==0){send_packet(packet(h,NULL,0,1),1);if(h.flags)sel.stopped=1;}
     else if(is_sender&&source==1){if(h.flags){sel.stopped=1;eligible=0;if(!sel.stop_ns){sel.stop_ns=now()-sel.began;printf("TXAUDIT {\"frame\":%u,\"times\":[",ntohl(sel.id));for(unsigned q=0;q<sel.sent;q++)printf("%s[%lu,%lu]",q?",":"",sel.eligible_ns[q],sel.tx_ns[q]);printf("]}\n");}}else if(!sel.stopped&&ntohs(h.count)>sel.credit)sel.credit=ntohs(h.count);}
     else goto bad;
     if(source==1)application_phy_rx++;
     rte_pktmbuf_free(m);continue;
    }
    if(h.mode==3&&is_sender&&source==0&&policy==3){
     unsigned first=ntohs(h.seq),cnt=ntohs(h.count);
     if(sel.received!=256||first!=sel.plan_len||cnt!=sel.window||first+cnt>256||dl!=cnt*2)goto bad;
     for(unsigned z=0;z<cnt;z++){uint16_t q;memcpy(&q,data+2*z,2);q=ntohs(q);if(q<first||q>=first+cnt||sel.planned[q])goto bad;sel.planned[q]=1;sel.order[sel.plan_len++]=q;}
     sel.ready_ns[first/sel.window]=now()-sel.began;rte_pktmbuf_free(m);continue;
    }
    if(h.mode!=2||dl!=768||tid>=256||ntohs(h.seq)>=256||ntohs(h.count)!=1)goto bad;
    if(is_sender&&source==0){if(sel.seen[tid])goto bad;sel.seen[tid]=1;sel.received++;sel.last_rx=now()-sel.began;if(!sel.first_rx)sel.first_rx=sel.last_rx;memcpy(sel.rgb[tid],data,768);}
    else if(!is_sender&&source==1){if(sel.seen[tid])goto bad;sel.seen[tid]=1;sel.received++;if(rte_mempool_get(jobs,(void**)&j)){failed++;goto bad;}memset(j,0,sizeof(*j));j->h=h;memcpy(j->rgb,data,768);submit(j);}
    else goto bad;
    if(source==1)application_phy_rx++;
    rte_pktmbuf_free(m);continue;
bad:invalid++;rte_pktmbuf_free(m);
   }
  }
  if(!stop){schedule();transmit();}
 }
 worker_stop=1;rte_eal_mp_wait_lcore();printf("RESULT node=%u processed=%lu failed=%lu invalid=%lu wire=%lu reverse=%lu\n",node,processed,failed,invalid,wire,reverse_wire);dispatch_close(&dispatch);for(unsigned i=0;i<2;i++){rte_eth_dev_stop(ports[i]);rte_eth_dev_close(ports[i]);}rte_mempool_free(jobs);rte_eal_cleanup();sv1_free(&model);free(activation_states);return 0;
}
