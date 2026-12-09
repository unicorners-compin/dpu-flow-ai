#include "tile_model.h"
#include "tile_wire.h"
#include "semantic_model.h"
#include <arpa/inet.h>
#include <errno.h>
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
#include <rte_mbuf.h>
#include <rte_udp.h>
#include <rte_ring.h>
#include <rte_lcore.h>
#include <rte_launch.h>
#include <rte_pause.h>
#include "tile_dispatch.h"

static _Atomic int stop,workers_stop;
static uint64_t now_ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static void done(int sig){(void)sig;stop=1;}
static struct rte_ether_addr mac(const char *s){struct rte_ether_addr m;unsigned x[6];if(!s||sscanf(s,"%x:%x:%x:%x:%x:%x",x,x+1,x+2,x+3,x+4,x+5)!=6)rte_exit(1,"MAC required\n");for(int i=0;i<6;i++){if(x[i]>255)rte_exit(1,"MAC invalid\n");m.addr_bytes[i]=(uint8_t)x[i];}return m;}
static uint32_t ip_addr(int third,int fourth){char s[40];snprintf(s,sizeof(s),"198.18.%d.%d",third,fourth);struct in_addr a;inet_pton(AF_INET,s,&a);return a.s_addr;}
static int header_ok(const struct tile_header *h,unsigned bytes) {
    unsigned w=ntohs(h->width),height=ntohs(h->height),x=ntohs(h->x),y=ntohs(h->y);
    return !memcmp(h->magic,"TAI1",4) && h->version==TILE_VERSION && ntohs(h->header_length)==sizeof(*h) &&
        (ntohs(h->raw_length)==TILE_BYTES || (h->kind==TILE_LATENT && ntohs(h->raw_length)==BLOCK_BYTES)) && bytes==sizeof(*h)+ntohs(h->data_length) &&
        w && w<=4096 && height && height<=4096 && x<w && y<height && !(x%16) && !(y%16) &&
        ntohl(h->tile_id)==(y/16)*((w+15)/16)+x/16;
}
static struct rte_mbuf *packet(struct rte_mempool *pool,const struct rte_ether_addr *src,const struct rte_ether_addr *dst,
                              uint32_t sip,uint32_t dip,uint16_t sport,uint16_t dport,
                              const struct tile_header *header,const void *data,unsigned bytes) {
    struct rte_mbuf *m=rte_pktmbuf_alloc(pool);if(!m)return NULL;
    unsigned length=14+20+8+sizeof(*header)+bytes;
    struct rte_ether_hdr *e=(void*)rte_pktmbuf_append(m,length);
    if(!e){rte_pktmbuf_free(m);return NULL;}
    e->src_addr=*src;e->dst_addr=*dst;e->ether_type=htons(RTE_ETHER_TYPE_IPV4);
    struct rte_ipv4_hdr *ip=(void*)(e+1);memset(ip,0,sizeof(*ip));
    ip->version_ihl=0x45;ip->total_length=htons(length-14);ip->time_to_live=64;ip->next_proto_id=17;
    ip->src_addr=sip;ip->dst_addr=dip;
    struct rte_udp_hdr *udp=(void*)(ip+1);udp->src_port=htons(sport);udp->dst_port=htons(dport);
    udp->dgram_len=htons(length-34);udp->dgram_cksum=0;
    memcpy(udp+1,header,sizeof(*header));memcpy((char*)(udp+1)+sizeof(*header),data,bytes);
    ip->hdr_checksum=rte_ipv4_cksum(ip);udp->dgram_cksum=rte_ipv4_udptcp_cksum(ip,udp);
    m->ol_flags=0;return m;
}
/* Bounded partial blocks. Complete blocks leave the assembly table immediately.
 * Expiration permits recovery after a dropped tile without unbounded memory. */
struct assembly { uint32_t image,model; uint16_t bx,by,w,h,mask; uint64_t used; uint8_t rgb[BLOCK_BYTES]; };
static struct assembly assemblies[64];
static int assemble(const struct tile_header *h,const uint8_t *tile,uint8_t *block) {
    unsigned x=ntohs(h->x),y=ntohs(h->y),bx=x/64*64,by=y/64*64;
    unsigned w=ntohs(h->width),height=ntohs(h->height),cols=(w-bx+15)/16,rows=(height-by+15)/16;
    if(cols>4)cols=4;
    if(rows>4)rows=4;
    uint16_t expected=0;for(unsigned r=0;r<rows;r++)for(unsigned c=0;c<cols;c++)expected|=1u<<(r*4+c);
    struct assembly *a=NULL,*free_slot=NULL;uint64_t now=now_ns();
    for(unsigned i=0;i<64;i++) {
        struct assembly *v=&assemblies[i];
        if(v->mask && now-v->used>UINT64_C(2000000000))v->mask=0;
        if(!v->mask){if(!free_slot)free_slot=v;continue;}
        if(v->image==h->image_id && v->model==h->model_id && v->bx==bx && v->by==by && v->w==w && v->h==height){a=v;break;}
    }
    if(!a){a=free_slot;if(!a)return -1;a->image=h->image_id;a->model=h->model_id;a->bx=bx;a->by=by;a->w=w;a->h=height;}
    unsigned ox=x-bx,oy=y-by;uint16_t bit=1u<<((oy/16)*4+ox/16);
    if(a->mask&bit)return -1;
    for(unsigned r=0;r<16;r++)memcpy(a->rgb+((oy+r)*64+ox)*3,tile+r*48,48);
    a->mask|=bit;a->used=now;
    if(a->mask!=expected)return 0;
    unsigned valid_w=w-bx<64?w-bx:64,valid_h=height-by<64?height-by:64;
    for(unsigned r=0;r<64;r++)for(unsigned c=0;c<64;c++)
        memcpy(block+(r*64+c)*3,a->rgb+(((r<valid_h?r:valid_h-1)*64)+(c<valid_w?c:valid_w-1))*3,3);
    a->mask=0;return 1;
}
/* Charge frame + FCS + preamble/SFD + IFG to the software link budget. */
#define PENDING 512
static struct rte_mbuf *pending[PENDING];
static unsigned qhead,qcount;
static uint64_t eligible;
static uint64_t pacing_bps=100000;
struct job {
    struct tile_header h;
    const struct tile_model *model;
    uint64_t enqueued,wait_ns,compute;
    unsigned worker;
    unsigned stage;
    uint8_t levels[16];
    uint8_t rgb[BLOCK_BYTES];
    int8_t latent[LATENT_BYTES];
};
struct runtime {
    int node,bypass; unsigned workers;
    uint16_t sdp,physical;
    struct rte_ether_addr front,remote,back,host;
    struct rte_mempool *packets,*jobs;
    struct tile_dispatch dispatch;
    uint64_t worker_counts[17];
    uint64_t rx,processed,tx,echo,invalid,failed,compute,queue_ns,queue_max,wire,frames,flight,peak;
};
static struct runtime rt;
/* One bounded frame, no first compressed block before complete source arrival.
 * Only the I/O core mutates assembly/phase; the policy worker owns rgb/levels
 * exclusively between submit and completion. Metadata is copied after completion. */
static struct {
    unsigned phase,w,h,pw,ph,received,total,next,blocks;
    uint64_t began,filled,policy_ns;
    struct tile_header header;
    const struct tile_model *model;
    uint8_t seen[512],rgb[1024*1024*3],levels[4096];
} frame;
static struct {
    uint64_t frames,tiles,policy_ns,fill_ns,first_tx_ns,wire_budget,residual_bytes,counts[3],id,mode;
    uint8_t levels[4096];unsigned n;
} semantic_last;
static int collect_frame(const struct tile_header *h,const uint8_t *rgb,const struct tile_model *model) {
    unsigned w=ntohs(h->width),height=ntohs(h->height),x=ntohs(h->x),y=ntohs(h->y);
    uint64_t now=now_ns();if(w>1024 || height>1024)return -1;
    if(frame.phase==1 && now-frame.began>UINT64_C(10000000000))frame.phase=0;
    if(!frame.phase) {
        frame.phase=1;frame.w=w;frame.h=height;frame.pw=(w+63)/64*64;frame.ph=(height+63)/64*64;
        frame.total=((w+15)/16)*((height+15)/16);frame.received=0;frame.began=now;frame.header=*h;frame.model=model;memset(frame.seen,0,sizeof(frame.seen));
    }
    if(frame.phase!=1 || frame.header.image_id!=h->image_id || frame.header.model_id!=h->model_id || frame.w!=w || frame.h!=height)return -1;
    unsigned index=ntohl(h->tile_id);if(index>=frame.total || (frame.seen[index/8]&(1u<<(index%8))))return -1;
    for(unsigned yy=0;yy<16;yy++)memcpy(frame.rgb+((y+yy)*frame.pw+x)*3,rgb+yy*48,48);
    frame.seen[index/8]|=1u<<(index%8);frame.received++;
    if(frame.received!=frame.total)return 0;
    for(unsigned yy=0;yy<frame.ph;yy++)for(unsigned xx=0;xx<frame.pw;xx++)if(yy>=height || xx>=w)
        memcpy(frame.rgb+(yy*frame.pw+xx)*3,frame.rgb+((yy<height?yy:height-1)*frame.pw+(xx<w?xx:w-1))*3,3);
    frame.phase=2;frame.filled=now_ns();return 1;
}
static void infer(struct job *j) {
    uint64_t started=now_ns();j->wait_ns=started-j->enqueued;
    if(j->stage==1)j->stage=semantic_plan(j->model,frame.rgb,frame.pw,frame.ph,frame.levels,NULL,NULL)?4:1;
    else if(rt.node==52)tile_encode(j->model,j->rgb,j->latent);
    else if(j->model->format==4)semantic_decode(j->model,j->latent,j->levels,j->rgb);
    else tile_decode(j->model,j->latent,j->rgb);
    j->compute=now_ns()-started;
}
static int worker(void *arg) {
    unsigned port=(unsigned)(uintptr_t)arg;
    while(!workers_stop) {
        struct tile_task t;
        if(dispatch_take(&rt.dispatch,port,&t)){rte_pause();continue;}
        struct job *j=t.ptr; j->worker=port; infer(j);
        dispatch_complete(&rt.dispatch,port,&t);
    }
    return 0;
}
static void transmit(struct rte_mbuf *m,uint16_t target) {
    if(!m){rt.failed++;return;}
    if(target==rt.physical) {
        if(qcount<PENDING){pending[(qhead+qcount)%PENDING]=m;qcount++;}
        else{rt.failed++;rte_pktmbuf_free(m);}
    } else if(rte_eth_tx_burst(target,0,&m,1)==1)rt.tx++;
    else{rt.failed++;rte_pktmbuf_free(m);}
}
static void finish(struct job *j) {
    if(j->stage==1 || j->stage==4) {
        rt.flight--;frame.policy_ns=j->compute;
        if(j->stage==4 || stop){frame.phase=0;rt.failed++;rte_mempool_put(rt.jobs,j);return;}
        unsigned n=frame.pw*frame.ph/256;semantic_last.frames++;semantic_last.tiles=frame.total;
        semantic_last.policy_ns=j->compute;semantic_last.fill_ns=frame.filled-frame.began;semantic_last.first_tx_ns=0;
        semantic_last.n=n;semantic_last.id=ntohl(frame.header.image_id);semantic_last.mode=j->model->policy_mode;
        memcpy(semantic_last.levels,frame.levels,n);memset(semantic_last.counts,0,sizeof(semantic_last.counts));
        for(unsigned i=0;i<n;i++)semantic_last.counts[frame.levels[i]/6]++;
        semantic_last.residual_bytes=6*n;frame.blocks=frame.pw/64*(frame.ph/64);semantic_last.wire_budget=frame.blocks*262;
        frame.next=0;frame.phase=3;
        printf("SEMANTIC_PLAN image=%lu mode=%lu tiles=%u fill_ns=%lu policy_ns=%lu wire_budget=%lu levels=%lu,%lu,%lu\n",semantic_last.id,semantic_last.mode,frame.total,semantic_last.fill_ns,semantic_last.policy_ns,semantic_last.wire_budget,semantic_last.counts[0],semantic_last.counts[1],semantic_last.counts[2]);
        rte_mempool_put(rt.jobs,j);return;
    }
    rt.flight--;rt.processed++;rt.worker_counts[j->worker]++;rt.compute+=j->compute;rt.queue_ns+=j->wait_ns;
    if(j->wait_ns>rt.queue_max)rt.queue_max=j->wait_ns;
    struct tile_header h=j->h;
    if(stop){rte_mempool_put(rt.jobs,j);return;}
    if(rt.node==52) {
        h.encode_ns=htonl((uint32_t)j->compute);h.decode_ns=0;
        uint8_t wire[LATENT_BYTES];unsigned bytes=LATENT_BYTES;const void *data=j->latent;
        if(j->model->format==4){bytes=semantic_pack(j->latent,j->levels,wire);data=wire;}
        h.kind=TILE_LATENT;h.raw_length=htons(BLOCK_BYTES);h.data_length=htons(bytes);
        if(bytes)transmit(packet(rt.packets,&rt.front,&rt.remote,ip_addr(124,52),ip_addr(124,53),TILE_PORT,TILE_PORT,&h,data,bytes),rt.physical);else rt.failed++;
    } else {
        h.decode_ns=htonl((uint32_t)j->compute);h.kind=TILE_DECODED;h.data_length=htons(TILE_BYTES);h.raw_length=htons(TILE_BYTES);
        unsigned bx=ntohs(h.x),by=ntohs(h.y),w=ntohs(h.width),height=ntohs(h.height);
        for(unsigned dy=0;dy<64 && by+dy<height;dy+=16)for(unsigned dx=0;dx<64 && bx+dx<w;dx+=16) {
            uint8_t tile[TILE_BYTES];
            for(unsigned r=0;r<16;r++)memcpy(tile+r*48,j->rgb+((dy+r)*64+dx)*3,48);
            h.x=htons(bx+dx);h.y=htons(by+dy);h.tile_id=htonl(((by+dy)/16)*((w+15)/16)+(bx+dx)/16);
            transmit(packet(rt.packets,&rt.back,&rt.host,ip_addr(53,2),ip_addr(53,1),TILE_PORT,TILE_RETURN_PORT,&h,tile,TILE_BYTES),rt.sdp);
        }
    }
    rte_mempool_put(rt.jobs,j);
}
static void submit(struct job *j) {
    j->enqueued=now_ns();rt.flight++;if(rt.flight>rt.peak)rt.peak=rt.flight;
    if(!rt.workers){j->worker=0;infer(j);finish(j);}
    else if(dispatch_submit(&rt.dispatch,j)){rt.failed++;rt.flight--;rte_mempool_put(rt.jobs,j);}
}
static void release_frame_blocks(void) {
    if(frame.phase!=3)return;
    for(unsigned k=0;k<16 && frame.next<frame.blocks && rt.flight+qcount<384;k++) {
        struct job *j;if(rte_mempool_get(rt.jobs,(void**)&j))break;
        unsigned bx=(frame.next%(frame.pw/64))*64,by=(frame.next/(frame.pw/64))*64;
        j->stage=0;j->h=frame.header;j->model=frame.model;j->h.x=htons(bx);j->h.y=htons(by);
        j->h.tile_id=htonl(by/16*((frame.w+15)/16)+bx/16);
        for(unsigned y=0;y<64;y++)memcpy(j->rgb+y*64*3,frame.rgb+((by+y)*frame.pw+bx)*3,64*3);
        for(unsigned t=0;t<16;t++)j->levels[t]=frame.levels[(by/16+t/4)*(frame.pw/16)+bx/16+t%4];
        frame.next++;submit(j);
    }
    if(frame.next==frame.blocks)frame.phase=4;
}
static void counters(const char *tag) {
    printf("WORKERS backend=%s counts=",rt.dispatch.event?"event":"ring");
    for(unsigned i=1;i<=rt.workers;i++)printf("%s%lu",i==1?"":",",rt.worker_counts[i]);
    printf("\n");
    printf("%s workers=%u rx=%lu processed=%lu tx=%lu echo=%lu invalid=%lu tx_failed=%lu compute_ns=%lu queue_ns=%lu queue_max_ns=%lu inflight_peak=%lu network_frame_bytes=%lu network_wire_bytes=%lu\n",tag,rt.workers,rt.rx,rt.processed,rt.tx,rt.echo,rt.invalid,rt.failed,rt.compute,rt.queue_ns,rt.queue_max,rt.peak,rt.frames,rt.wire);
}
int main(int argc,char **argv) {
    const char *node_s=getenv("TILE_NODE"),*modelpath=getenv("TILE_MODEL"),*hostmac=getenv("TILE_HOST_MAC");
    if(!node_s || (strcmp(node_s,"52") && strcmp(node_s,"53")) || !modelpath || !hostmac)return 2;
    const char *physical_port=getenv("TILE_PHYSICAL_PORT");
    if(!physical_port)physical_port="eth1";
    if(strcmp(physical_port,"eth0") && strcmp(physical_port,"eth1"))return 2;
    unsigned physical_index=(unsigned)(physical_port[3]-'0');
    const char *physical_pci=physical_index?"0002:03:00.0":"0002:02:00.0";
    const char *rate=getenv("TILE_LINK_BPS"),*workers=getenv("TILE_WORKERS");
    const char *kernel=getenv("TILE_KERNEL"),*backend=getenv("TILE_DISPATCH");
    if(!backend)backend="ring";
    if(strcmp(backend,"ring") && strcmp(backend,"event"))return 2;
    if(!kernel)kernel="reference";
    if(strcmp(kernel,"reference") && strcmp(kernel,"spatial") && strcmp(kernel,"phase") && strcmp(kernel,"reuse") && strcmp(kernel,"row"))return 2;
    unsigned spatial=!strcmp(kernel,"row")?4:!strcmp(kernel,"reuse")?3:!strcmp(kernel,"phase")?2:!strcmp(kernel,"spatial");
    if(rate && strcmp(rate,"100000") && strcmp(rate,"1000000"))return 2;
    pacing_bps=rate?strtoull(rate,NULL,10):100000;
    if(workers) { char *end; unsigned long n=strtoul(workers,&end,10); if(!*workers || *end || n>16)return 2; }
    rt.workers=workers?(unsigned)atoi(workers):0;rt.node=atoi(node_s);rt.bypass=!strcmp(modelpath,"bypass");
    if(!rt.workers && !strcmp(backend,"event"))return 2;
    int peer=105-rt.node;
    struct tile_model model={0};if(!rt.bypass && tile_model_load(&model,modelpath))return 3;
    model.spatial_kernel=spatial;
    struct tile_model alternatives[9]={0};
    if(!rt.bypass) {
        const char *names[]={"cnn","depthwise","int8","bnn","plain","stream","semantic","uniform","texture"};
        const char *slash=strrchr(modelpath,'/');if(!slash)return 3;
        for(unsigned i=0;i<9;i++) {
            char path[1024];int n=snprintf(path,sizeof(path),"%.*s/%s.bin",(int)(slash-modelpath),modelpath,names[i]);
            if(n<0 || (size_t)n>=sizeof(path))return 3;
            if(tile_model_load(&alternatives[i],path) && i<4)return 3;
            alternatives[i].spatial_kernel=spatial;
        }
    }
    if(rte_eal_init(argc,argv)<0)return 4;
    if(rte_eth_dev_count_avail()!=2 || rte_lcore_count()!=1+rt.workers)rte_exit(1,"Expected ports/lcore count mismatch\n");
    if(rte_eth_dev_get_port_by_name("0002:0f:00.2",&rt.sdp) || rte_eth_dev_get_port_by_name(physical_pci,&rt.physical))rte_exit(1,"Expected device names absent\n");
    char text[40];snprintf(text,sizeof(text),"02:dc:00:00:%d:0%u",rt.node,physical_index);rt.front=mac(text);
    snprintf(text,sizeof(text),"02:dc:00:00:%d:0%u",peer,physical_index);rt.remote=mac(text);
    snprintf(text,sizeof(text),"02:dc:00:00:%d:fe",rt.node);rt.back=mac(text);rt.host=mac(hostmac);
    rt.packets=rte_pktmbuf_pool_create("tile_pool",8191,256,0,RTE_MBUF_DEFAULT_BUF_SIZE,rte_socket_id());
    rt.jobs=rte_mempool_create("tile_jobs",511,sizeof(struct job),0,0,NULL,NULL,NULL,NULL,rte_socket_id(),0);
    if(!rt.packets || !rt.jobs)rte_exit(1,"mempool failed\n");
    if(rt.workers)dispatch_init(&rt.dispatch,rt.workers,!strcmp(backend,"event"));
    uint16_t ports[2]={rt.sdp,rt.physical};
    for(unsigned i=0;i<2;i++) {
        struct rte_eth_conf conf={0};uint16_t p=ports[i];
        if(rte_eth_dev_configure(p,1,1,&conf)<0 || rte_eth_rx_queue_setup(p,0,1024,rte_eth_dev_socket_id(p),NULL,rt.packets)<0 || rte_eth_tx_queue_setup(p,0,1024,rte_eth_dev_socket_id(p),NULL)<0)rte_exit(1,"port setup failed\n");
        if(p==rt.physical && rte_eth_dev_default_mac_addr_set(p,&rt.front)<0)rte_exit(1,"physical MAC setup failed\n");
        if(rte_eth_dev_start(p)<0)rte_exit(1,"port start failed\n");
        if(p==rt.physical) {
            int rc=rte_eth_fec_set(p,RTE_ETH_FEC_MODE_CAPA_MASK(NOFEC));
            if(rc<0 && rc!=-ENOTSUP)rte_exit(1,"FEC off failed: %d\n",rc);
        }
        rte_eth_promiscuous_enable(p);
    }
    signal(SIGINT,done);signal(SIGTERM,done);setvbuf(stdout,NULL,_IONBF,0);
    unsigned core,worker_port=0;
    RTE_LCORE_FOREACH_WORKER(core)if(rte_eal_remote_launch(worker,(void*)(uintptr_t)++worker_port,core))rte_exit(1,"worker launch failed\n");
    printf("READY node=%d model_id=%u workers=%u link_bps=%lu kernel=%s backend=%s physical_port=%s physical_pci=%s\n",rt.node,model.id,rt.workers,pacing_bps,kernel,backend,physical_port,physical_pci);
    uint64_t next=now_ns()+UINT64_C(10000000000);
    while(!stop || rt.flight) {
        if(rt.workers) {
            struct job *j;
            for(unsigned k=0;k<32 && !dispatch_done(&rt.dispatch,(void**)&j);k++)finish(j);
        }
        if(!stop)release_frame_blocks();
        if(frame.phase==4 && !rt.flight && !qcount)frame.phase=0;
        if(frame.phase==1 && now_ns()-frame.began>UINT64_C(10000000000)){printf("SEMANTIC_TIMEOUT image=%u received=%u expected=%u\n",ntohl(frame.header.image_id),frame.received,frame.total);frame.phase=0;}
        for(unsigned source=0;source<2 && !stop;source++) {
            uint16_t p=ports[source];struct rte_mbuf *batch[32];uint16_t n=rte_eth_rx_burst(p,0,batch,32);
            for(unsigned k=0;k<n;k++) {
                struct rte_mbuf *m=batch[k];rt.rx++;
                if(rte_pktmbuf_linearize(m)<0 || rte_pktmbuf_pkt_len(m)<42)goto discard;
                struct rte_ether_hdr *e=rte_pktmbuf_mtod(m,struct rte_ether_hdr*);
                if(e->ether_type!=htons(RTE_ETHER_TYPE_IPV4))goto discard;
                struct rte_ipv4_hdr *ip=(void*)(e+1);unsigned len=ntohs(ip->total_length);
                if(ip->version_ihl!=0x45 || ip->next_proto_id!=17 || len<28 || len+14>rte_pktmbuf_pkt_len(m) || (ntohs(ip->fragment_offset)&0x3fff) || rte_ipv4_cksum(ip)!=0)goto discard;
                struct rte_udp_hdr *udp=(void*)(ip+1);
                if(ntohs(udp->dgram_len)!=len-20 || (udp->dgram_cksum && rte_ipv4_udptcp_cksum_verify(ip,udp)))goto discard;
                int status=0;
                if(p==rt.sdp && ip->src_addr==ip_addr(rt.node,1) && ip->dst_addr==ip_addr(rt.node,2)) {
                    if(udp->dst_port==htons(9026) && len==44 && !memcmp(udp+1,"TSTA",4)) {
                        uint32_t requested;memcpy(&requested,(char*)(udp+1)+4,4);requested=ntohl(requested);
                        uint32_t available=requested?0:model.id;
                        if(requested==model.id)available=model.id;
                        for(unsigned j=0;j<9;j++)if(requested && requested==alternatives[j].id)available=requested;
                        uint32_t reply[3]={htonl(available),htonl(rt.node),htonl((uint32_t)pacing_bps)};
                        memcpy(udp+1,"TST2",4);memcpy((char*)(udp+1)+4,reply,sizeof(reply));status=1;
                    } else if(udp->dst_port==htons(9028) && len==132 && !memcmp(udp+1,"TSFA",4)) {
                        uint64_t values[12]={semantic_last.frames,semantic_last.tiles,semantic_last.policy_ns,semantic_last.fill_ns,semantic_last.first_tx_ns,semantic_last.wire_budget,semantic_last.residual_bytes,semantic_last.counts[0],semantic_last.counts[1],semantic_last.counts[2],semantic_last.id,semantic_last.mode};
                        for(unsigned j=0;j<12;j++)values[j]=htobe64(values[j]);
                        uint32_t n=htonl(semantic_last.n);memcpy(udp+1,"TSF2",4);memcpy((char*)(udp+1)+4,&n,4);memcpy((char*)(udp+1)+8,values,sizeof(values));status=1;
                    } else if(udp->dst_port==htons(9029) && len==40 && !memcmp(udp+1,"TSFM",4)) {
                        uint32_t id,offset;memcpy(&id,(char*)(udp+1)+4,4);memcpy(&offset,(char*)(udp+1)+8,4);id=ntohl(id);offset=ntohl(offset);
                        if(id!=semantic_last.id || offset>=semantic_last.n)goto discard;
                        unsigned count=semantic_last.n-offset;if(count>512)count=512;
                        if(!rte_pktmbuf_append(m,count+4))goto discard;
                        uint32_t fields[3]={htonl(id),htonl(offset),htonl(count)};memcpy(udp+1,"TSM4",4);memcpy((char*)(udp+1)+4,fields,12);memcpy((char*)(udp+1)+16,semantic_last.levels+offset,count);
                        ip->total_length=htons(20+8+16+count);udp->dgram_len=htons(8+16+count);status=1;
                    } else if(udp->dst_port==htons(9027) && len==132 && !memcmp(udp+1,"TSTM",4)) {
                        struct rte_eth_stats stats={0},physical_stats={0};rte_eth_stats_get(rt.sdp,&stats);rte_eth_stats_get(rt.physical,&physical_stats);stats.imissed+=physical_stats.imissed;stats.rx_nombuf+=physical_stats.rx_nombuf;
                        uint64_t values[12]={rt.processed,rt.tx,rt.failed,rt.compute,rt.queue_ns,rt.queue_max,rt.frames,rt.wire,rt.flight,rt.peak,stats.imissed,stats.rx_nombuf};
                        for(unsigned j=0;j<12;j++)values[j]=htobe64(values[j]);
                        uint32_t count=htonl(rt.workers);memcpy(udp+1,"TSM2",4);memcpy((char*)(udp+1)+4,&count,4);memcpy((char*)(udp+1)+8,values,sizeof(values));status=1;
                    }
                }
                if(p==rt.sdp && ip->dst_addr==ip_addr(rt.node,2) && (udp->dst_port==htons(9000) || status)) {
                    struct rte_ether_addr temp=e->src_addr;e->src_addr=e->dst_addr;e->dst_addr=temp;
                    uint32_t addr=ip->src_addr;ip->src_addr=ip->dst_addr;ip->dst_addr=addr;
                    uint16_t port=udp->src_port;udp->src_port=udp->dst_port;udp->dst_port=port;
                    ip->hdr_checksum=0;ip->hdr_checksum=rte_ipv4_cksum(ip);udp->dgram_cksum=0;m->ol_flags=0;
                    if(rte_eth_tx_burst(rt.sdp,0,&m,1)==1)rt.echo++;else{rt.failed++;rte_pktmbuf_free(m);}continue;
                }
                if(udp->dst_port!=htons(TILE_PORT) || len<28+sizeof(struct tile_header))goto discard;
                struct tile_header h;memcpy(&h,udp+1,sizeof(h));if(!header_ok(&h,len-28))goto discard;
                const struct tile_model *selected=ntohl(h.model_id)==model.id?&model:NULL;
                for(unsigned j=0;j<9;j++)if(alternatives[j].id && ntohl(h.model_id)==alternatives[j].id)selected=&alternatives[j];
                if(!selected)goto discard;
                uint8_t *data=(void*)((char*)(udp+1)+sizeof(h));
                if(rt.node==52 && p==rt.sdp && ip->src_addr==ip_addr(52,1) && ip->dst_addr==ip_addr(52,2) && h.kind==TILE_RAW && ntohs(h.data_length)==TILE_BYTES) {
                    if(rt.bypass) {
                        h.kind=TILE_BYPASS;transmit(packet(rt.packets,&rt.front,&rt.remote,ip_addr(124,52),ip_addr(124,53),TILE_PORT,TILE_PORT,&h,data,TILE_BYTES),rt.physical);rt.processed++;
                    } else {
                        if(selected->format==4) {
                            int ready=collect_frame(&h,data,selected);if(ready<0)goto discard;
                            if(ready){struct job *j;if(rte_mempool_get(rt.jobs,(void**)&j)){frame.phase=0;rt.failed++;}else{j->stage=1;j->model=selected;j->h=h;submit(j);}}
                            rte_pktmbuf_free(m);continue;
                        }
                        uint8_t block[BLOCK_BYTES];int ready=assemble(&h,data,block);
                        if(ready<0)goto discard;
                        if(!ready){rte_pktmbuf_free(m);continue;}
                        struct job *j;if(rte_mempool_get(rt.jobs,(void**)&j)){rt.failed++;rte_pktmbuf_free(m);continue;}
                        unsigned bx=ntohs(h.x)/64*64,by=ntohs(h.y)/64*64;
                        h.x=htons(bx);h.y=htons(by);h.tile_id=htonl((by/16)*((ntohs(h.width)+15)/16)+bx/16);
                        j->stage=0;j->h=h;j->model=selected;memcpy(j->rgb,block,BLOCK_BYTES);submit(j);
                    }
                } else if(rt.node==53 && p==rt.physical && ip->src_addr==ip_addr(124,52) && ip->dst_addr==ip_addr(124,53) && h.kind==(rt.bypass?TILE_BYPASS:TILE_LATENT) && (selected->format==4 || ntohs(h.data_length)==(rt.bypass?TILE_BYTES:LATENT_BYTES)) && ntohs(h.raw_length)==(rt.bypass?TILE_BYTES:BLOCK_BYTES)) {
                    if(rt.bypass) {
                        h.kind=TILE_DECODED;transmit(packet(rt.packets,&rt.back,&rt.host,ip_addr(53,2),ip_addr(53,1),TILE_PORT,TILE_RETURN_PORT,&h,data,TILE_BYTES),rt.sdp);rt.processed++;
                    } else {
                        if(ntohs(h.x)%64 || ntohs(h.y)%64)goto discard;
                        struct job *j;if(rte_mempool_get(rt.jobs,(void**)&j)){rt.failed++;rte_pktmbuf_free(m);continue;}
                        j->stage=0;j->h=h;j->model=selected;
                        if(selected->format==4){if(semantic_unpack(data,ntohs(h.data_length),j->latent,j->levels)){rte_mempool_put(rt.jobs,j);goto discard;}}
                        else memcpy(j->latent,data,LATENT_BYTES);
                        submit(j);
                    }
                } else goto discard;
                rte_pktmbuf_free(m);continue;
discard:
                rt.invalid++;rte_pktmbuf_free(m);
            }
        }
        uint64_t current=now_ns();
        if(qcount && current>=eligible && !stop) {
            struct rte_mbuf *out=pending[qhead];unsigned bytes=rte_pktmbuf_pkt_len(out);
            if(rte_eth_tx_burst(rt.physical,0,&out,1)==1) {
                if(frame.phase>=3 && !semantic_last.first_tx_ns)semantic_last.first_tx_ns=now_ns()-frame.began;
                qhead=(qhead+1)%PENDING;qcount--;rt.tx++;rt.frames+=bytes;rt.wire+=bytes+24;
                eligible=now_ns()+((bytes+24)*UINT64_C(8000000000)+pacing_bps-1)/pacing_bps;
            }
        }
        if(now_ns()>=next){counters("COUNTERS");next=now_ns()+UINT64_C(10000000000);}
    }
    workers_stop=1;rte_eal_mp_wait_lcore();counters("RESULT");
    while(qcount){rte_pktmbuf_free(pending[qhead]);qhead=(qhead+1)%PENDING;qcount--;}
    if(rt.workers)dispatch_close(&rt.dispatch);
    rte_mempool_free(rt.jobs);
    for(unsigned i=0;i<2;i++){rte_eth_dev_stop(ports[i]);rte_eth_dev_close(ports[i]);}
    rte_eal_cleanup();return 0;
}
