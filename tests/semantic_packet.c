#include "../src/semantic_model.h"
#include <assert.h>
#include <string.h>
int main(void) {
    int8_t z[256],out[256];uint8_t q[16],got[16],wire[256];
    for(unsigned i=0;i<256;i++)z[i]=(int8_t)(i*37+11);
    for(unsigned trial=0;trial<200;trial++) {
        unsigned expected=52;
        for(unsigned i=0;i<16;i++){q[i]=((trial/(i%5+1)+i)%3)*6;expected+=q[i];}
        unsigned n=semantic_pack(z,q,wire);assert(n==expected);
        assert(!semantic_unpack(wire,n,out,got));assert(!memcmp(q,got,16));assert(!memcmp(z,out,48));
        for(unsigned i=0;i<16;i++)for(unsigned c=0;c<12;c++)assert(out[48+c*16+i]==(c<q[i]?z[48+c*16+i]:0));
        assert(semantic_unpack(wire,n-1,out,got));assert(semantic_unpack(wire,n+1,out,got));
        wire[48]|=3;assert(semantic_unpack(wire,n,out,got));
    }
    q[0]=5;assert(!semantic_pack(z,q,wire));return 0;
}
