#pragma once

__device__ inline xlns32 nearest_add(xlns32 x, xlns32 y) {
    const xlns32 lx = x & xlns32_logmask, ly = y & xlns32_logmask;
    if (ly == 0) {
        return x;
    }
    if (lx == 0) {
        return y;
    }
    const xlns32 big = lx > ly ? x : y;
    const xlns32 z = lx > ly ? lx - ly : ly - lx;
    const float d = (float) z / (float) xlns32_scale;
    const float inverse_ln2 = 1.44269504f;
    float change;
    if ((x ^ y) & xlns32_signmask) {
        if (z == 0) {
            return xlns32_zero;
        }
        change = d < 1.0f ? log2f(-expm1f(-d * 0.693147181f)) : log1pf(-exp2f(-d)) * inverse_ln2;
    } else {
        change = log1pf(exp2f(-d)) * inverse_ln2;
    }
    const int step = (int) floorf(change * (float) xlns32_scale + 0.5f);
    const int log = (int) (big & xlns32_logmask) + step;
    if (log <= 0) {
        return xlns32_zero;
    }
    return (big & xlns32_signmask) | (log > (int) xlns32_logmask ? xlns32_logmask : (xlns32) log);
}
