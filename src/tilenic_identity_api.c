#include "tilenic_model_identity.h"
int tn_model_check(const char *p,const char *s,const char *c){struct family_model m;int rc=tn_model_load(&m,p,s,c);if(!rc)family_free(&m);return rc;}
