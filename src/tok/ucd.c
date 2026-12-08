#include "ucd.h"

#include <stddef.h>

#include "ucd_tables.inc"

static int in_table(const uint32_t (*t)[2], size_t n, uint32_t cp) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < t[mid][0]) hi = mid;
        else if (cp > t[mid][1]) lo = mid + 1;
        else return 1;
    }
    return 0;
}

int m1_ucd_class(uint32_t cp) {
    if (cp < 0x80) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return M1_CLS_LM;
        if (cp >= '0' && cp <= '9') return M1_CLS_NUM;
        if ((cp >= 9 && cp <= 13) || cp == 32) return M1_CLS_SPACE;
        return M1_CLS_OTHER;
    }
    if (in_table(ucd_lm, sizeof ucd_lm / sizeof ucd_lm[0], cp)) return M1_CLS_LM;
    if (in_table(ucd_num, sizeof ucd_num / sizeof ucd_num[0], cp)) return M1_CLS_NUM;
    if (in_table(ucd_space, sizeof ucd_space / sizeof ucd_space[0], cp)) return M1_CLS_SPACE;
    return M1_CLS_OTHER;
}
