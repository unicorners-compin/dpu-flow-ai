/* Application-local compatibility for the lab's 4.14.76 BSP, not a global
 * DPDK/kernel change. Link with --wrap=otx2_mbox_get_rsp and opt in explicitly.
 * Official v19.11 uses four uint8_t counts at byte 20 and arrays at byte 24;
 * v21.11 uses uint16_t counts and arrays at byte 28. Both report version 9.
 * https://github.com/DPDK/dpdk/blob/v19.11/drivers/common/octeontx2/otx2_mbox.h
 * https://github.com/DPDK/dpdk/blob/v21.11/drivers/common/octeontx2/otx2_mbox.h
 * Restrict adaptation to the leased PF3. Preserve returned vector values;
 * invalid vectors remain invalid and the PMD must reject them normally. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

struct otx2_mbox;
int __real_otx2_mbox_get_rsp(struct otx2_mbox *,int,void **);
int __wrap_otx2_mbox_get_rsp(struct otx2_mbox *m,int id,void **msg) {
    int rc=__real_otx2_mbox_get_rsp(m,id,msg);
    const char *enabled=getenv("TILE_LEGACY_MSIX");
    if(rc || !msg || !*msg || !enabled || strcmp(enabled,"1"))return rc;
    /* Mailbox is device memory: libc memcpy may issue unaligned vector loads
     * and fault on ARM. Use naturally aligned, volatile 16-bit MMIO reads. */
    const volatile uint16_t *old=*msg;
    uint16_t hdr[5];for(unsigned i=0;i<5;i++)hdr[i]=old[i];
    if(hdr[0]!=0x0c00 || hdr[1]!=5)return rc;
    /* The lab returns the first response at mailbox offset 16, padded to the
     * requested response size. Require space for all four legacy arrays. */
    uint16_t packed0=old[10],packed1=old[11];
    uint16_t counts[4]={packed0&255,packed0>>8,packed1&255,packed1>>8};
    if(hdr[2]!=0xbeef || hdr[3]!=9 || hdr[4]<16+24+2048 ||
       counts[0]>32 || counts[1]>17 || counts[2]>1 || counts[3])return -EPROTO;
    static _Thread_local _Alignas(64) uint8_t translated[4096];
    memset(translated,0,sizeof(translated));
    for(unsigned i=0;i<10;i++) {
        uint16_t v=old[i];memcpy(translated+2*i,&v,2);
    }
    for(unsigned i=0;i<4;i++) {
        memcpy(translated+20+2*i,counts+i,2);
    }
    for(unsigned i=0;i<1024;i++) {
        uint16_t v=old[12+i];memcpy(translated+28+2*i,&v,2);
    }
    *msg=translated;
    return rc;
}
