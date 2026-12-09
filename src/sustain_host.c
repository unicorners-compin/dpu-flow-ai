/* Continuous native I/O, independent of Python/GPU. All payloads/orders checked. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <endian.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>
#define NSLOTS 8
#define PIXELS 196608
struct __attribute__((packed)) header {char magic[4];uint32_t frame;uint64_t model;uint16_t seq,count;uint32_t crc;uint16_t tile;uint8_t mode,flags;uint16_t length,reserved;};
_Static_assert(sizeof(struct header)==32,"header size");
struct item {uint8_t rgb[256][768];uint32_t crc[256];uint16_t order[256];};
struct frame {uint32_t id;unsigned active,sample,tx,ack,rx,used,requested,waiting,stopped,fin,total;uint8_t seen[256];uint64_t began,decision;float probability;};
static struct item *items;static unsigned nitems,slots,semantic,inference,min_frames;
static struct frame frames[NSLOTS];static uint64_t mid,start,ended,limit_ns,launched,completed,sent,received,acked,feedbacks,invalid,duplicates,drops,peak_frames,peak_pending;static int error_code,finished;
static int tx,fb,rx52,rx53;static struct sockaddr_in to52,to53;static pthread_t thread;static pthread_mutex_t mutex=PTHREAD_MUTEX_INITIALIZER;static FILE *logfile;
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return (uint64_t)t.tv_sec*1000000000+t.tv_nsec;}
static int sock(unsigned node,unsigned port){int fd=socket(AF_INET,SOCK_DGRAM|SOCK_NONBLOCK,0);if(fd<0)return -1;int size=8*1024*1024,one=1;setsockopt(fd,SOL_SOCKET,SO_RCVBUF,&size,sizeof(size));setsockopt(fd,SOL_SOCKET,SO_RXQ_OVFL,&one,sizeof(one));struct sockaddr_in a={.sin_family=AF_INET,.sin_port=htons(port)};char ip[40];snprintf(ip,sizeof(ip),"198.18.%u.1",node);inet_pton(AF_INET,ip,&a.sin_addr);if(bind(fd,(void*)&a,sizeof(a))){close(fd);return -1;}return fd;}
static struct header hdr(uint32_t frame){struct header h={.magic={'S','E','L','2'},.frame=htonl(frame),.model=htobe64(mid)};return h;}
static int feedback(struct frame *f,int stop,unsigned credit){struct header h=hdr(f->id);h.mode=254;h.flags=stop;h.count=htons(credit);if(sendto(fb,&h,32,0,(void*)&to53,sizeof(to53))!=32){error_code=10;return -1;}feedbacks++;return 0;}
static void read_socket(int fd,unsigned node){
 for(unsigned k=0;k<128;k++){
  uint8_t buf[1024],anc[64];struct sockaddr_in peer;struct iovec iov={buf,sizeof(buf)};struct msghdr msg={.msg_name=&peer,.msg_namelen=sizeof(peer),.msg_iov=&iov,.msg_iovlen=1,.msg_control=anc,.msg_controllen=sizeof(anc)};
  ssize_t len=recvmsg(fd,&msg,MSG_DONTWAIT);if(len<0){if(errno!=EAGAIN&&errno!=EWOULDBLOCK)error_code=11;break;}
  for(struct cmsghdr *c=CMSG_FIRSTHDR(&msg);c;c=CMSG_NXTHDR(&msg,c))if(c->cmsg_level==SOL_SOCKET&&c->cmsg_type==SO_RXQ_OVFL){uint32_t count;memcpy(&count,CMSG_DATA(c),4);if(count>drops)drops=count;}
  struct header h;if(len<32){invalid++;error_code=12;break;}memcpy(&h,buf,32);uint32_t fid=ntohl(h.frame);struct frame *f=NULL;for(unsigned i=0;i<slots;i++)if(frames[i].active&&frames[i].id==fid)f=frames+i;
  char peer_ip[40];snprintf(peer_ip,sizeof(peer_ip),"198.18.%u.2",node);struct in_addr expected;inet_pton(AF_INET,peer_ip,&expected);
  if(!f||memcmp(h.magic,"SEL2",4)||be64toh(h.model)!=mid||peer.sin_addr.s_addr!=expected.s_addr){invalid++;error_code=13;break;}
  unsigned seq=ntohs(h.seq),tile=ntohs(h.tile);
  if(node==52&&h.mode==252&&len==32&&seq<=256&&seq>=f->ack){acked+=seq-f->ack;f->ack=seq;continue;}
  if(node==53&&h.mode==253&&len==32&&seq<=256){f->fin=1;f->total=seq;continue;}
  if(node!=53||h.mode!=2||len!=800||seq>=256||tile>=256||ntohs(h.length)!=768||ntohs(h.count)!=1){invalid++;error_code=14;break;}
  struct item *it=items+f->sample;unsigned wanted=semantic?it->order[seq]:seq;
  if(tile!=wanted||h.crc!=it->crc[tile]||memcmp(buf+32,it->rgb[tile],768)){invalid++;error_code=15;break;}
  if(f->seen[seq]){duplicates++;error_code=16;break;}f->seen[seq]=1;f->rx++;received++;
 }
}
static void *loop(void *unused){(void)unused;
 while(1){
  pthread_mutex_lock(&mutex);uint64_t stamp=now();if(error_code||stamp-start>UINT64_C(600000000000)){if(!error_code)error_code=17;finished=1;ended=stamp;pthread_mutex_unlock(&mutex);break;}
  read_socket(rx52,52);read_socket(rx53,53);
  unsigned active=0;
  for(unsigned i=0;i<slots;i++){
   struct frame *f=frames+i;
   if(f->active&&!inference&&f->rx==256&&!f->stopped){f->used=256;f->decision=now();f->stopped=1;feedback(f,1,256);}
   if(f->active&&f->fin&&f->rx==f->total&&f->ack==256){
    if(!f->stopped||f->tx!=256||f->total<f->used||(inference&&f->total-f->used>16)){error_code=18;break;}
    uint64_t done=now();fprintf(logfile,"{\"ordinal\":%lu,\"frame\":%u,\"sample\":%u,\"input_tiles\":%u,\"used_tiles\":%u,\"received_tiles\":%u,\"start_ns\":%lu,\"decision_ns\":%lu,\"finish_ns\":%lu,\"probability\":%.9g}\n",completed,f->id,f->sample,f->tx,f->used,f->total,f->began-start,f->decision-f->began,done-start,f->probability);completed++;f->active=0;
   }
   if(!f->active&&(stamp-start<limit_ns||launched<min_frames)){
    memset(f,0,sizeof(*f));f->active=1;f->id=(uint32_t)(launched+1);f->sample=launched%nitems;f->began=now();launched++;
   }
   active+=f->active;
  }
  if(active>peak_frames)peak_frames=active;
  unsigned budget=32;
  for(unsigned i=0;i<slots&&budget;i++){
   struct frame *f=frames+i;
   while(f->active&&f->tx<256&&sent-acked<512&&budget){
    uint8_t buf[800];struct header h=hdr(f->id);h.seq=htons(f->tx);h.count=htons(1);h.tile=htons(f->tx);h.mode=2;h.flags=semantic;h.length=htons(768);h.reserved=htons(inference?32:256);h.crc=items[f->sample].crc[f->tx];memcpy(buf,&h,32);memcpy(buf+32,items[f->sample].rgb[f->tx],768);
    ssize_t n=sendto(tx,buf,800,0,(void*)&to52,sizeof(to52));if(n!=800){if(errno!=EAGAIN&&errno!=EWOULDBLOCK)error_code=19;break;}sent++;f->tx++;budget--;
   }
  }
  if(sent-acked>peak_pending)peak_pending=sent-acked;
  if(!active&&launched>=min_frames&&now()-start>=limit_ns){finished=1;ended=now();pthread_mutex_unlock(&mutex);break;}
  pthread_mutex_unlock(&mutex);
  /* Yield only when no source work was possible; receiver progress remains live. */
  if(budget==32){struct timespec pause={0,10000};nanosleep(&pause,NULL);}
 }
 fflush(logfile);return NULL;
}
int sustain_start(const char *dataset,const char *orders,const char *output,uint64_t model,unsigned count,unsigned concurrent,unsigned bnn,unsigned yolo,double seconds,unsigned minimum){
 if(concurrent<1||concurrent>8||!count)return -1;memset(frames,0,sizeof(frames));nitems=count;slots=concurrent;semantic=bnn;inference=yolo;mid=model;limit_ns=(uint64_t)(seconds*1e9);min_frames=minimum;
 launched=completed=sent=received=acked=feedbacks=invalid=duplicates=drops=peak_frames=peak_pending=0;error_code=finished=0;items=calloc(count,sizeof(*items));if(!items)return -2;
 FILE *data=fopen(dataset,"rb"),*ord=fopen(orders,"rb");if(!data||!ord)return -3;
 for(unsigned i=0;i<count;i++){
  if(fread(items[i].rgb,1,PIXELS,data)!=PIXELS||fread(items[i].order,2,256,ord)!=256)return -4;
  for(unsigned j=0;j<256;j++)items[i].crc[j]=htonl(crc32(0,items[i].rgb[j],768));
 }
 fclose(data);fclose(ord);logfile=fopen(output,"w");if(!logfile)return -5;
 tx=sock(52,0);fb=sock(53,0);rx52=sock(52,9032);rx53=sock(53,9032);if(tx<0||fb<0||rx52<0||rx53<0)return -6;
 to52=(struct sockaddr_in){.sin_family=AF_INET,.sin_port=htons(9030)};to53=to52;inet_pton(AF_INET,"198.18.52.2",&to52.sin_addr);inet_pton(AF_INET,"198.18.53.2",&to53.sin_addr);
 start=now();ended=0;return pthread_create(&thread,NULL,loop,NULL);
}
/* Claim one ready checkpoint, making a compact RGB image for the classifier. */
int sustain_ready(uint8_t *rgb,uint32_t *meta){
 pthread_mutex_lock(&mutex);
 for(unsigned i=0;i<slots;i++){
  struct frame *f=frames+i;if(!f->active||f->stopped||f->waiting||f->used>=256)continue;unsigned target=f->used+16;int ready=1;for(unsigned j=f->used;j<target;j++)if(!f->seen[j])ready=0;if(!ready)continue;
  memset(rgb,114,PIXELS);struct item *it=items+f->sample;
  for(unsigned j=0;j<target;j++){unsigned tile=semantic?it->order[j]:j,y=tile/16*16,x=tile%16*16;for(unsigned r=0;r<16;r++)memcpy(rgb+((y+r)*256+x)*3,it->rgb[tile]+r*48,48);}
  f->waiting=1;f->requested=target;meta[0]=i;meta[1]=f->id;meta[2]=f->sample;meta[3]=target;pthread_mutex_unlock(&mutex);return 1;
 }
 pthread_mutex_unlock(&mutex);return 0;
}
int sustain_decide(unsigned slot,uint32_t fid,double probability,unsigned stop_now){
 pthread_mutex_lock(&mutex);if(slot>=slots){pthread_mutex_unlock(&mutex);return -1;}struct frame *f=frames+slot;
 if(slot>=slots||!f->active||f->id!=fid||!f->waiting){pthread_mutex_unlock(&mutex);return -1;}
 f->used=f->requested;f->waiting=0;f->probability=(float)probability;
 if(stop_now||f->used==256){f->stopped=1;f->decision=now();feedback(f,1,f->used);}else feedback(f,0,f->used+32>256?256:f->used+32);
 pthread_mutex_unlock(&mutex);return 0;
}
int sustain_status(char *buffer,unsigned size){pthread_mutex_lock(&mutex);uint64_t stamp=ended?ended:now();int n=snprintf(buffer,size,"{\"elapsed_s\":%.9f,\"launched\":%lu,\"completed\":%lu,\"sent_tiles\":%lu,\"received_tiles\":%lu,\"acked_input_tiles\":%lu,\"feedback_packets\":%lu,\"invalid\":%lu,\"duplicates\":%lu,\"socket_drops\":%lu,\"peak_frames\":%lu,\"peak_pending_input\":%lu,\"error\":%d,\"finished\":%d}",(stamp-start)/1e9,launched,completed,sent,received,acked,feedbacks,invalid,duplicates,drops,peak_frames,peak_pending,error_code,finished);pthread_mutex_unlock(&mutex);return n;}
int sustain_join(void){pthread_join(thread,NULL);close(tx);close(fb);close(rx52);close(rx53);fclose(logfile);free(items);items=NULL;return error_code;}

void sustain_abort(void){pthread_mutex_lock(&mutex);error_code=99;pthread_mutex_unlock(&mutex);}
