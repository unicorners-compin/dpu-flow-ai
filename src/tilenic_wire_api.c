#include "tilenic_wire_service.h"
#include <stdlib.h>
void *tn_wire_open(uint64_t initial){struct tn_wire_service *w=malloc(sizeof(*w));if(w)tn_wire_init(w,initial);return w;}
void tn_wire_close(void *w){free(w);}
int tn_wire_begin(void *w,uint64_t ns,unsigned bytes,uint64_t rate){return tn_wire_commit(w,ns,bytes,rate);}
int tn_wire_end(void *w,uint64_t ns){return tn_wire_finish(w,ns);}
uint64_t tn_wire_deadline(void *w){return ((struct tn_wire_service*)w)->emit_deadline_ns;}
