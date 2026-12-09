#ifndef TILENIC_QUEUE_OVERFLOW_H
#define TILENIC_QUEUE_OVERFLOW_H
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#define TN_QUEUE_MAX 256u
#define TN_QUEUE_IDS 1024u /* One four-frame episode, reset between episodes. */
enum tn_queue_policy { TN_FIFO_TAIL=0, TN_PRIORITY_TAIL=1, TN_PRIORITY_PUSHOUT=2 };
struct tn_queue_entry { unsigned id; float score; uint64_t serial, ready_ns; };
struct tn_queue {
    unsigned policy, capacity, count;
    uint8_t seen[TN_QUEUE_IDS];
    struct tn_queue_entry entries[TN_QUEUE_MAX];
    uint64_t offered, admitted, tail_drop_count, pushout_evict_count, committed;
};
static inline int tn_queue_init(struct tn_queue *q, unsigned policy, unsigned capacity) {
    if (!q || policy > TN_PRIORITY_PUSHOUT || !(capacity==64 || capacity==128 || capacity==256))
        return -1;
    memset(q,0,sizeof(*q)); q->policy=policy; q->capacity=capacity; return 0;
}
/* Entry admission requires an already completed score, never a future one.
 * Result=1 admitted, 0 tail-dropped, -1 invalid. Evicted id is UINT_MAX if none. */
static inline int tn_queue_admit(struct tn_queue *q, unsigned id, float score,
                                 uint64_t ready_ns, uint64_t now_ns, unsigned *evicted) {
    if (!q || !evicted || id >= TN_QUEUE_IDS || q->seen[id] || !isfinite(score) || ready_ns > now_ns)
        return -1;
    *evicted=UINT_MAX; q->seen[id]=1;
    struct tn_queue_entry incoming={id,score,q->offered++,ready_ns};
    if (q->count < q->capacity) {
        q->entries[q->count++]=incoming; q->admitted++; return 1;
    }
    unsigned worst=0;
    for (unsigned i=1;i<q->count;i++)
        if (q->entries[i].score < q->entries[worst].score ||
            (q->entries[i].score == q->entries[worst].score && q->entries[i].serial > q->entries[worst].serial)) worst=i;
    if (q->policy == TN_PRIORITY_PUSHOUT && score > q->entries[worst].score) {
        *evicted=q->entries[worst].id;
        q->entries[worst]=incoming; q->pushout_evict_count++; q->admitted++; return 1;
    }
    q->tail_drop_count++; return 0;
}
static inline int tn_queue_peek(const struct tn_queue *q) {
    if (!q || !q->count) return -1;
    unsigned best=0;
    for (unsigned i=1;i<q->count;i++) {
        int better = q->policy == TN_FIFO_TAIL ? q->entries[i].serial < q->entries[best].serial :
            q->entries[i].score > q->entries[best].score ||
            (q->entries[i].score == q->entries[best].score && q->entries[i].serial < q->entries[best].serial);
        if (better) best=i;
    }
    return (int)q->entries[best].id;
}
static inline int tn_queue_commit(struct tn_queue *q, unsigned id) {
    if (!q || tn_queue_peek(q)!=(int)id) return -1;
    for (unsigned i=0;i<q->count;i++) if (q->entries[i].id==id) {
        q->entries[i]=q->entries[--q->count]; q->committed++; return 0;
    }
    return -1;
}
/* The committed packet belongs to the wire, outside the Q queued descriptors;
 * it cannot be selected as a push-out victim. All policies use this convention. */
#endif
