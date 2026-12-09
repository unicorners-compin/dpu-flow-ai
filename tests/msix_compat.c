#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
struct otx2_mbox;
static _Alignas(64) uint16_t reply[2048];
int __real_otx2_mbox_get_rsp(struct otx2_mbox *m,int id,void **out) {
    (void)m;(void)id;*out=reply;return 0;
}
int __wrap_otx2_mbox_get_rsp(struct otx2_mbox *,int,void **);
int main(void) {
    reply[0]=0x0c00;reply[1]=5;reply[2]=0xbeef;reply[3]=9;reply[4]=3632;
    reply[8]=7;reply[9]=0xffff;reply[10]=0x1102;reply[11]=1;
    for(unsigned i=0;i<1024;i++)reply[12+i]=(uint16_t)(i%127);
    reply[12+256+16]=0xffff;
    void *out;
    unsetenv("TILE_LEGACY_MSIX");
    assert(!__wrap_otx2_mbox_get_rsp(0,0,&out) && out==reply);
    setenv("TILE_LEGACY_MSIX","1",1);
    assert(!__wrap_otx2_mbox_get_rsp(0,0,&out) && out!=reply);
    const uint16_t *modern=out;
    assert(modern[10]==2 && modern[11]==17 && modern[12]==1 && modern[13]==0);
    assert(!memcmp(modern,reply,20));
    assert(!memcmp(modern+14,reply+12,2048));
    assert(modern[14+256+16]==0xffff);
    assert(modern[14+1024]==0);
    reply[0]=0x0800;
    assert(!__wrap_otx2_mbox_get_rsp(0,0,&out) && out==reply);
    reply[0]=0x0c00;reply[11]=32;
    assert(__wrap_otx2_mbox_get_rsp(0,0,&out)==-EPROTO);
    reply[11]=1;reply[4]=1024;
    assert(__wrap_otx2_mbox_get_rsp(0,0,&out)==-EPROTO);
    return 0;
}
