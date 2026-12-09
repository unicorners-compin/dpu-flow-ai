#include "sv1_model.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char **argv){
 if(argc!=5&&argc!=6)return 2;struct sv1_model m;if(sv1_load(&m,argv[1]))return 3;
 FILE *in=fopen(argv[2],"rb"),*out=fopen(argv[3],"wb");if(!in||!out)return 4;
 unsigned mode=(unsigned)atoi(argv[4]);uint8_t rgb[768],data[768],recon[768];
 if(mode==7){
  struct sv1_online o;if(argc!=6||sv1_online_load(&o,argv[5]))return 7;
  uint8_t frame[196608],actions[256],base[3];float h[1024],gains[512];unsigned w=17,r=48;
  if(fread(frame,1,sizeof(frame),in)!=sizeof(frame))return 8;
  for(unsigned i=0;i<256;i++){for(unsigned y=0;y<16;y++)for(unsigned x=0;x<48;x++)rgb[y*48+x]=frame[(((i/16)*16+y)*256+(i%16)*16)*3+x];sv1_analyze(&m,rgb,base,h);sv1_local_score(&m,h,base,i,gains+i*2);int action=sv1_online_choose(&o,i,w,r,gains+i*2);if(action<0)return 9;actions[i]=(uint8_t)action;w-=action==1;r-=action==2;}
  fwrite(actions,1,256,out);fwrite(gains,4,512,out);free(o.v);fclose(in);fclose(out);sv1_free(&m);return 0;
 }
 if(mode>=3){uint8_t *frame=malloc(196608),actions[256];float scores[512]={0};if(!frame||fread(frame,1,196608,in)!=196608||sv1_plan(&m,frame,mode,2,actions,scores,NULL))return 6;fwrite(actions,1,256,out);fwrite(scores,4,512,out);free(frame);fclose(in);fclose(out);sv1_free(&m);return 0;}
 while(fread(rgb,1,768,in)==768){unsigned n=sv1_encode(&m,rgb,mode,data);if(!n||sv1_decode(&m,data,n,mode,recon))return 5;fwrite(data,1,n,out);fwrite(recon,1,768,out);}
 fclose(in);fclose(out);sv1_free(&m);return 0;
}
