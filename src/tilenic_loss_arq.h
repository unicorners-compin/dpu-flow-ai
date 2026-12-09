#ifndef TILENIC_LOSS_ARQ_H
#define TILENIC_LOSS_ARQ_H
#include <stdint.h>
#include <string.h>
#include <limits.h>

#define TN_ARQ_MAX 256u
#define TN_ARQ_RTT_NS UINT64_C(20000000)
enum tn_transport { TN_UDP = 0, TN_SR_OOO = 1, TN_SR_HOL = 2 };
static inline uint64_t tn_mix64(uint64_t x) {
    x += UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}
/* Exact rational comparison on a 64-bit uniform grid; no float thresholds. */
static inline int tn_probability(uint64_t draw, unsigned numerator, unsigned denominator) {
    return (__uint128_t)draw * denominator < ((__uint128_t)numerator << 64);
}
struct tn_ge {
    uint64_t seed, cluster_key, opportunities;
    unsigned percent, bad;
    uint32_t attempts[TN_ARQ_MAX];
    uint8_t delivered[TN_ARQ_MAX];
};
static inline int tn_ge_init(struct tn_ge *ge, uint64_t seed, uint64_t cluster_key,
                             unsigned percent) {
    if (!ge || !(percent == 0 || percent == 2 || percent == 5 || percent == 10 || percent == 15))
        return -1;
    memset(ge, 0, sizeof(*ge));
    ge->seed = seed; ge->cluster_key = cluster_key; ge->percent = percent;
    ge->bad = percent ? (unsigned)tn_probability(tn_mix64(seed ^ cluster_key ^ UINT64_C(0x4745494e4954)), percent, 100) : 0;
    return 0;
}
/* Loss is the state at this opportunity; transition then determines NEXT state.
 * Every transmitted attempt advances once. Queue evictions do not call here. */
static inline int tn_ge_next(struct tn_ge *ge, unsigned rank, uint32_t attempt) {
    if (!ge || rank >= TN_ARQ_MAX || ge->delivered[rank] || ge->attempts[rank] == UINT32_MAX ||
        attempt != ge->attempts[rank] + 1) return -1;
    ge->attempts[rank] = attempt;
    ge->opportunities++;
    if (!ge->percent) { ge->delivered[rank] = 1; return 0; }
    int lost = (int)ge->bad;
    uint64_t draw = tn_mix64(ge->seed ^ ge->cluster_key ^ tn_mix64(rank) ^
                             tn_mix64((uint64_t)attempt << 32) ^ UINT64_C(0x47455452414e));
    if (ge->bad) {
        if (tn_probability(draw, 1, 4)) ge->bad = 0;
    } else if (tn_probability(draw, ge->percent, 4 * (100 - ge->percent))) {
        ge->bad = 1;
    }
    if (!lost) ge->delivered[rank] = 1;
    return lost;
}
struct tn_arq {
    unsigned mode, count, window, receive_base;
    uint8_t received[TN_ARQ_MAX], delivered[TN_ARQ_MAX], acked[TN_ARQ_MAX];
    uint32_t attempts[TN_ARQ_MAX];
    uint64_t due_ns[TN_ARQ_MAX], ack_ns[TN_ARQ_MAX], release_ns[TN_ARQ_MAX];
    uint64_t previous_emit_ns, pending_commit_ns;
    int pending_rank;
};
static inline int tn_arq_init(struct tn_arq *arq, unsigned mode, unsigned count, unsigned window) {
    if (!arq || mode > TN_SR_HOL || !count || count > TN_ARQ_MAX || !window || window > count)
        return -1;
    memset(arq, 0, sizeof(*arq));
    arq->mode = mode; arq->count = count; arq->window = window; arq->pending_rank = -1;
    return 0;
}
static inline int tn_arq_is_acked(const struct tn_arq *arq, unsigned rank, uint64_t now_ns) {
    return arq->received[rank] && arq->ack_ns[rank] <= now_ns;
}
/* Peek is side-effect free. HOL and OOO have IDENTICAL TX/ACK algorithms. */
static inline int tn_arq_choose(const struct tn_arq *arq, uint64_t now_ns) {
    if (!arq || arq->pending_rank >= 0) return -1;
    unsigned inflight = 0;
    int retry = -1;
    for (unsigned rank = 0; rank < arq->count; rank++) {
        if (!arq->attempts[rank]) continue;
        if (arq->mode != TN_UDP && !tn_arq_is_acked(arq, rank, now_ns)) {
            inflight++;
            if (arq->due_ns[rank] <= now_ns &&
                (retry < 0 || arq->due_ns[rank] < arq->due_ns[retry])) retry = (int)rank;
        }
    }
    if (retry >= 0) return retry;
    if (arq->mode != TN_UDP && inflight >= arq->window) return -1;
    for (unsigned rank = 0; rank < arq->count; rank++)
        if (!arq->attempts[rank]) return (int)rank;
    return -1;
}
static inline int tn_arq_begin(struct tn_arq *arq, unsigned rank, uint64_t commit_ns) {
    if (!arq || rank >= arq->count || commit_ns < arq->previous_emit_ns ||
        tn_arq_choose(arq, commit_ns) != (int)rank || arq->attempts[rank] == UINT32_MAX)
        return -1;
    arq->pending_rank = (int)rank;
    arq->pending_commit_ns = commit_ns;
    arq->attempts[rank]++;
    return 0;
}
/* Caller MUST commit/finish the trace-service packet as well. This function
 * only models feedback and application delivery; it cannot grant wire credit. */
static inline int tn_arq_receive(struct tn_arq *arq, unsigned rank, uint64_t emit_ns, int lost) {
    if (!arq || rank >= arq->count || arq->pending_rank != (int)rank ||
        emit_ns <= arq->pending_commit_ns || (lost != 0 && lost != 1) ||
        emit_ns > UINT64_MAX - TN_ARQ_RTT_NS) return -1;
    arq->pending_rank = -1; arq->previous_emit_ns = emit_ns;
    arq->due_ns[rank] = emit_ns + TN_ARQ_RTT_NS;
    if (!lost && !arq->received[rank]) {
        arq->received[rank] = 1;
        arq->ack_ns[rank] = emit_ns + TN_ARQ_RTT_NS;
        if (arq->mode != TN_SR_HOL) {
            arq->delivered[rank] = 1; arq->release_ns[rank] = emit_ns;
        }
    }
    if (arq->mode == TN_SR_HOL) {
        while (arq->receive_base < arq->count && arq->received[arq->receive_base]) {
            unsigned next = arq->receive_base++;
            arq->delivered[next] = 1; arq->release_ns[next] = emit_ns;
        }
    }
    return 0;
}
#endif
