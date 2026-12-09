/* Finite DPU-only restoration check: hardware eventdev scorer -> physical NIC.
 * Wire: Ethernet 0x88b5; six network-order u32 words (magic, run, frame,
 * rank, tile, IEEE754 score bits), followed by exactly 768 RGB bytes. */
#include "scorer_family.h"
#include "pipeline_dispatch.h"
#include <rte_ethdev.h>
#include <rte_mbuf.h>
#include <rte_launch.h>
#include <rte_ip.h>
#include <rte_udp.h>
#include "r_socket_wire.h"
#include <stdatomic.h>
#include <arpa/inet.h>
#include <math.h>
#include <float.h>
#include <time.h>
#include <stdlib.h>

#define N 256
#define FRAMES 4
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && FLT_MAX_EXP==128,
               "Transcript scores require IEEE754 binary32");
struct job { unsigned tile; float score; };
static struct job jobs[N];
static struct family_model model;
static struct tile_dispatch dispatch;
static uint8_t rgb[N*768];
static uint8_t originals[N][900];
static unsigned lengths[N];
static _Atomic int stop;
static _Atomic int score_enabled=1;
static uint64_t first_rx,last_rx;
static uint64_t now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return (uint64_t)t.tv_sec*1000000000+t.tv_nsec; }
static int worker(void *unused) {
 (void)unused;
 while(!stop) {
  struct tile_task t;
  if(dispatch_take(&dispatch,1,&t)) { rte_pause(); continue; }
  struct job *j=t.ptr;
  j->score=score_enabled?family_score(&model,rgb+j->tile*768,j->tile):0;
  dispatch_complete(&dispatch,1,&t);
 }
 return 0;
}
static int cmp(const void *a,const void *b) {
 const struct job *x=a,*y=b;
 return x->score>y->score ? -1 : x->score<y->score ? 1 : (int)x->tile-(int)y->tile;
}
static struct r_image_header *parse_udp(struct rte_mbuf *m,unsigned payload) {
 if(rte_pktmbuf_linearize(m)||rte_pktmbuf_pkt_len(m)<74+payload) return NULL;
 uint8_t *p=rte_pktmbuf_mtod(m,uint8_t*);
 if(p[12]!=8||p[13]!=0) return NULL;
 struct rte_ipv4_hdr *ip=(void*)(p+14);
 if(ip->version_ihl!=0x45||ip->next_proto_id!=17||ntohs(ip->total_length)!=60+payload||
    (ntohs(ip->fragment_offset)&0x3fff)||rte_ipv4_cksum(ip)) return NULL;
 struct rte_udp_hdr *u=(void*)(ip+1);
 if(ntohs(u->dgram_len)!=40+payload||(u->dgram_cksum&&rte_ipv4_udptcp_cksum_verify(ip,u))) return NULL;
 if(payload) {
  if(u->dst_port!=htons(23992)||ip->src_addr!=htonl(0xc6123501)||ip->dst_addr!=htonl(0xc6123502))return NULL;
 } else if(u->src_port!=htons(23992)||ip->src_addr!=htonl(0xc6123502)||ip->dst_addr!=htonl(0xc6123501))return NULL;
 struct r_image_header *h=(void*)(u+1);
 if(memcmp(h->magic,"TNIC",4)||h->version!=1||ntohs(h->header_bytes)!=32||
    ntohs(h->width)!=256||ntohs(h->height)!=256||ntohs(h->tile_width)!=16||
    ntohs(h->tile_height)!=16||ntohs(h->payload_bytes)!=payload||ntohs(h->task)!=1||!h->session) return NULL;
 return h;
}
static uint32_t collect(uint16_t port,unsigned frame) {
 uint8_t seen[N]={0};unsigned count=0;uint32_t session=0;
 first_rx=last_rx=0;
 uint64_t deadline=now()+UINT64_C(20000000000);
 while(count<N) {
  struct rte_mbuf *batch[32];unsigned n=rte_eth_rx_burst(port,0,batch,32);
  for(unsigned k=0;k<n;k++) {
   struct rte_mbuf *m=batch[k];struct r_image_header *h=parse_udp(m,768);
   if(h&&h->kind==1&&ntohl(h->frame)==frame) {
    unsigned tile=ntohl(h->tile);if(tile>=N||seen[tile]++||(session&&session!=h->session)) rte_exit(5,"invalid image assembly\n");
    last_rx=now();if(!first_rx)first_rx=last_rx;
    session=h->session;lengths[tile]=rte_pktmbuf_pkt_len(m);
    if(lengths[tile]>900) rte_exit(5,"oversized tile packet\n");
    memcpy(originals[tile],rte_pktmbuf_mtod(m,void*),lengths[tile]);memcpy(rgb+tile*768,h+1,768);count++;
   }
   rte_pktmbuf_free(m);
  }
  if(now()>deadline) rte_exit(5,"r_socket ingress timeout\n");
 }
 return session;
}
static unsigned feedback(uint16_t physical,uint16_t sdp,unsigned frame,uint32_t session) {
  struct rte_mbuf *batch[32];unsigned n=rte_eth_rx_burst(physical,0,batch,32);
  for(unsigned k=0;k<n;k++) {
   struct rte_mbuf *m=batch[k];struct r_image_header *h=parse_udp(m,0);
   if(h&&(h->kind==2||h->kind==3)&&ntohl(h->frame)==frame&&h->session==session) {
    unsigned kind=h->kind;
    uint8_t *p=rte_pktmbuf_mtod(m,uint8_t*);const uint8_t host[6]={2,0x53,0,0,0x16,0x10},back[6]={2,0xdc,0,0,0x53,0xfe};
    memcpy(p,host,6);memcpy(p+6,back,6);
    if(rte_eth_tx_burst(sdp,0,&m,1)!=1) rte_exit(5,"completion relay failed\n");
    for(unsigned j=k+1;j<n;j++)rte_pktmbuf_free(batch[j]);return kind;
   }
   rte_pktmbuf_free(m);
  }
 return 0;
}
int main(int argc,char **argv) {
 int ingress=getenv("PAIR_UDP_INGRESS")!=NULL;
 unsigned frames=getenv("PAIR_FRAMES")?(unsigned)atoi(getenv("PAIR_FRAMES")):FRAMES;
 uint64_t rate=getenv("PAIR_RATE")?strtoull(getenv("PAIR_RATE"),NULL,10):1000000;
 if(!frames||frames>64||rate<100000||rate>1000000000)return 2;
 FILE *policies=getenv("PAIR_POLICIES")?fopen(getenv("PAIR_POLICIES"),"r"):NULL;
 if(getenv("PAIR_POLICIES")&&!policies)return 2;
 const char *model_path=getenv("PAIR_MODEL"),*corpus=getenv("PAIR_TILES"),*result=getenv("PAIR_ORDER");
 if(!model_path||!corpus||!result||family_load(&model,model_path)||model.kind!=2) return 2;
 FILE *input=ingress?NULL:fopen(corpus,"rb"),*order=fopen(result,"wb");
 if((!ingress&&!input)||!order) return 2;
 setvbuf(stdout,NULL,_IONBF,0);
 if(rte_eal_init(argc,argv)<0) return 3;
 uint16_t physical=0,sdp=UINT16_MAX;
 if(rte_lcore_count()!=2||rte_eth_dev_count_avail()!=(ingress?2:1)) rte_exit(4,"unexpected NICs or workers\n");
 if(ingress&&(rte_eth_dev_get_port_by_name("0002:02:00.0",&physical)||rte_eth_dev_get_port_by_name("0002:0f:00.2",&sdp))) rte_exit(4,"missing physical/SDP port\n");
 struct rte_mempool *pool=rte_pktmbuf_pool_create("pair_smoke",1023,0,0,RTE_MBUF_DEFAULT_BUF_SIZE,rte_socket_id());
 if(!pool) rte_exit(4,"mbuf pool failed\n");
 struct rte_eth_conf conf={0};
 uint16_t ports[2]={physical,sdp};
 for(unsigned i=0;i<(ingress?2u:1u);i++) {
  uint16_t p=ports[i];
  if(rte_eth_dev_configure(p,1,1,&conf)||rte_eth_rx_queue_setup(p,0,256,rte_socket_id(),NULL,pool)||
     rte_eth_tx_queue_setup(p,0,256,rte_socket_id(),NULL)||rte_eth_dev_start(p)) rte_exit(4,"NIC setup failed\n");
 }
 struct rte_ether_addr src;
 if(rte_eth_macaddr_get(physical,&src)) rte_exit(4,"MAC query failed\n");
 const uint8_t expected_src[6]={2,0xdc,0,0,0x53,0};
 if(memcmp(src.addr_bytes,expected_src,6)) rte_exit(4,"wrong source NIC\n");
 uint64_t deadline=now()+UINT64_C(15000000000);struct rte_eth_link link;
 do { rte_eth_link_get_nowait(physical,&link); if(link.link_status) break; rte_delay_us_sleep(10000); } while(now()<deadline);
 if(!link.link_status) rte_exit(4,"link timeout\n");
 dispatch_init(&dispatch,1,1);
 unsigned core=rte_get_next_lcore(rte_lcore_id(),1,0);
 if(rte_eal_remote_launch(worker,NULL,core)) rte_exit(4,"worker launch failed\n");
 puts("READY r_socket DPU scorer");
 unsigned total=0;
 for(unsigned frame=0;frame<frames;frame++) {
  unsigned policy=0;if(policies&&(fscanf(policies,"%u",&policy)!=1||policy>2))rte_exit(5,"invalid policy\n");
  uint64_t began=now();
  uint32_t session=ingress?collect(sdp,frame):0;
  if(ingress)began=first_rx;
  if(!ingress&&fread(rgb,768,N,input)!=N) rte_exit(5,"short input\n");
  uint64_t score_started=now(),input_ns=score_started-began;
  score_enabled=policy==0;
  unsigned sent=0,done=0;uint8_t seen[N]={0};deadline=now()+UINT64_C(10000000000);
  while(done<N) {
   while(sent<N) { jobs[sent].tile=sent;if(dispatch_submit(&dispatch,&jobs[sent])) break;sent++; }
   struct job *j;
   while(!dispatch_done(&dispatch,(void**)&j)) {
    if(j<jobs||j>=jobs+N||j->tile>=N||seen[j->tile]++||!isfinite(j->score)) rte_exit(5,"invalid score completion\n");
    done++;
   }
   if(now()>deadline) rte_exit(5,"score drain timeout\n");
  }
  if(!policy)qsort(jobs,N,sizeof(jobs[0]),cmp);
  uint64_t score_finished=now(),score_sort_ns=score_finished-score_started;
  uint64_t ready=score_finished-began;
  unsigned outcome=0,frame_sent=0;
  uint64_t next=now();
  for(unsigned rank=0;rank<N;rank++) {
   struct rte_mbuf *m=rte_pktmbuf_alloc(pool);if(!m) rte_exit(5,"mbuf exhaustion\n");
   unsigned bytes=ingress?lengths[jobs[rank].tile]:14+24+768;
   uint8_t *p=(uint8_t*)rte_pktmbuf_append(m,bytes);if(!p) rte_exit(5,"append failed\n");
   if(ingress)memcpy(p,originals[jobs[rank].tile],bytes);
   const uint8_t dst[6]={2,0xdc,0,0,0x52,0};memcpy(p,dst,6);memcpy(p+6,src.addr_bytes,6);if(!ingress){p[12]=0x88;p[13]=0xb5;}
   uint32_t bits;memcpy(&bits,&jobs[rank].score,4);
   uint32_t h[6]={htonl(0x544e4943),htonl(20261105),htonl(frame),htonl(rank),htonl(jobs[rank].tile),htonl(bits)};
   if(!ingress){memcpy(p+14,h,24);memcpy(p+38,rgb+jobs[rank].tile*768,768);}
   next+=((uint64_t)(bytes+24)*UINT64_C(8000000000)+rate-1)/rate;
   while(now()<next) {
    if(ingress&&(outcome=feedback(physical,sdp,frame,session)))break;
    rte_delay_us_sleep(25);
   }
   if(outcome){rte_pktmbuf_free(m);break;}
   if(ingress&&(outcome=feedback(physical,sdp,frame,session))){rte_pktmbuf_free(m);break;}
   deadline=now()+UINT64_C(5000000000);
   while(!rte_eth_tx_burst(physical,0,&m,1)) { if(now()>deadline) rte_exit(5,"TX timeout\n");rte_pause(); }
   if(fwrite(h,1,24,order)!=24) rte_exit(5,"order write failed\n");
   total++;frame_sent++;
   printf("{\"type\":\"tx\",\"frame\":%u,\"rank\":%u,\"tile\":%u,\"wire_bytes\":%u,\"elapsed_ns\":%lu}\n",frame,rank,jobs[rank].tile,bytes+24,now()-began);
  }
  if(ingress&&!outcome){deadline=now()+UINT64_C(35000000000);while(!(outcome=feedback(physical,sdp,frame,session)))if(now()>deadline)rte_exit(5,"receiver completion timeout\n");}
  /* Freeze measured completion before serial verification of every scored tile,
   * including tiles canceled by STOP. jobs[] is now in emission order. */
  uint64_t frame_finished=now(),reference_started=frame_finished;
  if(!policy)for(unsigned rank=0;rank<N;rank++) {
   unsigned tile=jobs[rank].tile;
   float reference=family_score(&model,rgb+tile*768,tile);
   if(memcmp(&jobs[rank].score,&reference,sizeof(reference))) rte_exit(5,"score reference mismatch\n");
  }
  uint64_t reference_check_ns=!policy?now()-reference_started:0;
  printf("{\"type\":\"frame\",\"frame\":%u,\"tiles\":%u,\"score_reference_checked\":%s,\"outcome\":%u,\"policy\":%u,\"input_ns\":%lu,\"score_sort_ns\":%lu,\"ready_ns\":%lu,\"elapsed_ns\":%lu,\"reference_check_ns\":%lu}\n",frame,frame_sent,!policy?"true":"false",outcome,policy,input_ns,score_sort_ns,ready,frame_finished-began,reference_check_ns);
 }
 if(!ingress&&fgetc(input)!=EOF) rte_exit(5,"extra input\n");
 stop=1;rte_eal_mp_wait_lcore();dispatch_close(&dispatch);
 for(unsigned i=0;i<(ingress?2u:1u);i++){rte_eth_dev_stop(ports[i]);rte_eth_dev_close(ports[i]);}rte_mempool_free(pool);
 if(rte_eal_cleanup()) return 6;
 if(input)fclose(input);if(fclose(order))return 6;family_free(&model);
 if(policies)fclose(policies);
 printf("{\"status\":\"complete\",\"packets\":%u,\"workers\":1,\"dispatch\":\"event_octeontx2\",\"rate_wire_bps\":%lu}\n",total,rate);
 return 0;
}
