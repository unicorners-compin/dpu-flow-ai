#ifndef TILENIC_MODEL_IDENTITY_H
#define TILENIC_MODEL_IDENTITY_H
#include "scorer_family.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <sys/wait.h>
#include <math.h>
/* Copy once to an unnamed private snapshot. Hash, CRC, header parse, and
 * family_load all consume these same bytes, closing the path-replacement race.
 * sha256sum is executed without a shell; absence/error fails closed. */
static inline int tn_model_load(struct family_model *m,const char *path,const char *sha,const char *crc_text){
 if(!path||!sha||strlen(sha)!=64||!crc_text||strlen(crc_text)!=8)return -1;
 for(unsigned i=0;i<64;i++)if(!((sha[i]>='0'&&sha[i]<='9')||(sha[i]>='a'&&sha[i]<='f')))return -1;
 for(unsigned i=0;i<8;i++)if(!((crc_text[i]>='0'&&crc_text[i]<='9')||(crc_text[i]>='a'&&crc_text[i]<='f')))return -1;
 FILE *in=fopen(path,"rb"),*snap=tmpfile();if(!in||!snap){if(in)fclose(in);if(snap)fclose(snap);return -1;}
 unsigned char b[1024];size_t n,total=0;uint32_t crc=UINT32_MAX;int rc=-1;
 while((n=fread(b,1,sizeof(b),in))){total+=n;if(total>10000||fwrite(b,1,n,snap)!=n)goto end;
  for(size_t i=0;i<n;i++){crc^=b[i];for(unsigned j=0;j<8;j++)crc=(crc>>1)^(UINT32_C(0xedb88320)&(0u-(crc&1)));}}
 if(ferror(in)||fflush(snap)||fseek(snap,0,SEEK_SET))goto end;
 if((crc^UINT32_MAX)!=(uint32_t)strtoul(crc_text,NULL,16))goto end;
 int fds[2];if(pipe(fds))goto end;pid_t pid=fork();
 if(pid==0){if(dup2(fileno(snap),STDIN_FILENO)<0||dup2(fds[1],STDOUT_FILENO)<0)_exit(125);close(fds[0]);close(fds[1]);execlp("sha256sum","sha256sum","-",(char*)NULL);_exit(126);}
 close(fds[1]);if(pid<0){close(fds[0]);goto end;}char digest[64];size_t got=0;
 while(got<64){ssize_t k=read(fds[0],digest+got,64-got);if(k<=0)break;got+=(size_t)k;}close(fds[0]);int status;
 if(waitpid(pid,&status,0)!=pid||!WIFEXITED(status)||WEXITSTATUS(status)||got!=64||memcmp(digest,sha,64))goto end;
 if(fseek(snap,0,SEEK_SET))goto end;
 char proc[64];if(snprintf(proc,sizeof(proc),"/proc/self/fd/%d",fileno(snap))<0||family_load(m,proc))goto end;
 static const int sizes[4]={7084,2140,5584,1835};
 if(m->kind<0||m->kind>3||total!=(size_t)sizes[m->kind]||m->n!=(m->kind==2?2:m->kind==3?4:3))goto bad;
 int head=m->kind==2?0:m->kind==3?2:1;
 for(int i=0;i<m->n;i++){
  struct family_layer *l=m->layers+i;
  if(l->stride<1||l->stride>2||l->co%l->groups||(l->quant!=0&&l->quant!=1)||!isfinite(l->input_scale)||l->input_scale<=0)goto bad;
  size_t weights=(size_t)(l->ci/l->groups)*l->co*l->k*l->k;
  for(int j=0;j<l->co;j++)if(!isfinite(l->b[j])||!isfinite(l->scale[j])||l->scale[j]<=0)goto bad;
  if(!l->quant)for(size_t j=0;j<weights;j++)if(!isfinite(l->w[j]))goto bad;
 }
 if(m->layers[head].ci!=37||m->layers[head].co!=32||m->layers[head].k!=1||m->layers[head].stride!=1||m->layers[head].groups!=1||m->layers[head+1].ci!=32||m->layers[head+1].co!=1||m->layers[head+1].k!=1||m->layers[head+1].stride!=1||m->layers[head+1].groups!=1)goto bad;
 if(m->kind==2){for(int j=0;j<16;j++)if(!isfinite(m->gain[j])||!isfinite(m->bias[j]))goto bad;}
 else if(m->kind==3){if(m->layers[0].ci!=3||m->layers[0].co!=3||m->layers[0].groups!=3||m->layers[0].k!=3||m->layers[0].stride!=2||m->layers[1].ci!=3||m->layers[1].co!=16||m->layers[1].groups!=1||m->layers[1].k!=1||m->layers[1].stride!=1)goto bad;}
 else if(m->layers[0].ci!=3||m->layers[0].co!=16||m->layers[0].groups!=1||m->layers[0].k!=3||m->layers[0].stride!=2)goto bad;
 rc=0;goto end;
 bad:family_free(m);
 end:fclose(in);fclose(snap);return rc;
}
#endif
