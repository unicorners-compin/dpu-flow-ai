#ifndef TILENIC_TRACE_SERVICE_H
#define TILENIC_TRACE_SERVICE_H
#include <stdint.h>
#include <stddef.h>
#include <limits.h>

struct tn_trace {
    const uint64_t *bps;
    size_t bins;
    uint64_t bin_ns;
    uint64_t phase_ns; /* Fixed from frame submission, never from first TX. */
};
struct tn_trace_link {
    uint64_t free_ns, commit_ns, deadline_ns;
    unsigned pending;
};

/* Integer integral in bit-nanoseconds, rounded UP only at the final nanosecond.
 * Return -2 on trace exhaustion. No wrap, interpolation, or idle credit. */
static inline int tn_trace_deadline(const struct tn_trace *trace, uint64_t start_ns,
                                    uint64_t bits, uint64_t *end_ns) {
    if (!trace || !trace->bps || !trace->bins || !trace->bin_ns || !bits || !end_ns)
        return -1;
    if (start_ns > UINT64_MAX - trace->phase_ns) return -1;
    uint64_t cursor = start_ns + trace->phase_ns;
    __uint128_t remaining = (__uint128_t)bits * UINT64_C(1000000000);
    while (remaining) {
        uint64_t index = cursor / trace->bin_ns;
        if (index >= trace->bins) return -2;
        uint64_t available_ns = trace->bin_ns - cursor % trace->bin_ns;
        uint64_t rate = trace->bps[index];
        __uint128_t service = (__uint128_t)rate * available_ns;
        if (rate && service >= remaining) {
            uint64_t duration = (uint64_t)(remaining / rate + (remaining % rate != 0));
            if (cursor > UINT64_MAX - duration) return -1;
            *end_ns = cursor + duration - trace->phase_ns;
            return 0;
        }
        remaining -= service; /* A zero-rate bin subtracts exactly zero. */
        if (cursor > UINT64_MAX - available_ns) return -1;
        cursor += available_ns;
    }
    return -1;
}
static inline void tn_trace_link_init(struct tn_trace_link *link, uint64_t initial_ns) {
    link->free_ns = initial_ns;
    link->commit_ns = link->deadline_ns = 0;
    link->pending = 0;
}
static inline int tn_trace_commit(struct tn_trace_link *link, const struct tn_trace *trace,
                                  uint64_t now_ns, unsigned wire_bytes) {
    uint64_t deadline;
    if (!link || link->pending || now_ns < link->free_ns || !wire_bytes || wire_bytes > 65536)
        return -1;
    int result = tn_trace_deadline(trace, now_ns, (uint64_t)wire_bytes * 8, &deadline);
    if (result) return result;
    link->pending = 1;
    link->commit_ns = now_ns;
    link->deadline_ns = deadline;
    return 0;
}
static inline int tn_trace_finish(struct tn_trace_link *link, uint64_t emit_ns) {
    if (!link || !link->pending || emit_ns < link->deadline_ns) return -1;
    link->free_ns = emit_ns; /* Actual completion, including scheduler jitter. */
    link->pending = 0;
    return 0;
}
#endif
