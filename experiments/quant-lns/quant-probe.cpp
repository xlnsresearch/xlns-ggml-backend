#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

static const int TOPK = 32;
static const int POS_BINS[] = {0, 4, 8, 16, 32, 64};
static const int N_BINS = sizeof(POS_BINS) / sizeof(POS_BINS[0]);

static std::vector<std::string> read_prompts(const char * path) {
    std::vector<std::string> out;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty()) out.push_back(line);
    }
    return out;
}

static void log_softmax(const float * x, int n, std::vector<double> & out) {
    double mx = x[0];
    for (int i = 1; i < n; i++) mx = std::max(mx, (double) x[i]);
    double s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double) x[i] - mx);
    const double lse = mx + std::log(s);
    out.resize(n);
    for (int i = 0; i < n; i++) out[i] = (double) x[i] - lse;
}

static double kl(const std::vector<double> & lp, const std::vector<double> & lq) {
    double s = 0;
    for (size_t v = 0; v < lp.size(); v++) {
        const double p = std::exp(lp[v]);
        if (p > 0) s += p * (lp[v] - lq[v]);
    }
    return s;
}

static double entropy(const std::vector<double> & lp) {
    double s = 0;
    for (double l : lp) {
        const double p = std::exp(l);
        if (p > 0) s -= p * l;
    }
    return s;
}

static int argmax(const float * x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

static int rank_of(const float * x, int n, int t) {
    int r = 0;
    for (int i = 0; i < n; i++) r += x[i] > x[t];
    return r;
}

static double mean_of(const float * x, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += x[i];
    return s / n;
}

static bool read_row(FILE * f, std::vector<float> & row) {
    return std::fread(row.data(), sizeof(float), row.size(), f) == row.size();
}

static double quantile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double idx = q * (v.size() - 1);
    const size_t lo = (size_t) idx;
    const size_t hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (idx - lo) * (v[hi] - v[lo]);
}

static double safe_cos(double xy, double xx, double yy) {
    return (xx > 0 && yy > 0) ? xy / std::sqrt(xx * yy) : 0.0;
}

static void put_array(FILE * fo, const char * key, const std::vector<double> & v) {
    std::fprintf(fo, ",\"%s\":[", key);
    for (size_t i = 0; i < v.size(); i++) std::fprintf(fo, "%s%.6g", i ? "," : "", v[i]);
    std::fprintf(fo, "]");
}

struct cos_parts {
    std::vector<double> xy, xx, yy;
    void add(double a, double b, double c) { xy.push_back(a); xx.push_back(b); yy.push_back(c); }
    double total() const {
        return safe_cos(std::accumulate(xy.begin(), xy.end(), 0.0), std::accumulate(xx.begin(), xx.end(), 0.0),
                        std::accumulate(yy.begin(), yy.end(), 0.0));
    }
    void ci(double & lo, double & hi) const {
        const size_t n = xy.size();
        if (n == 0) { lo = hi = 0; return; }
        std::mt19937_64 rng(12345);
        std::uniform_int_distribution<size_t> pick(0, n - 1);
        std::vector<double> boot;
        for (int b = 0; b < 2000; b++) {
            double a = 0, c = 0, d = 0;
            for (size_t i = 0; i < n; i++) {
                const size_t j = pick(rng);
                a += xy[j]; c += xx[j]; d += yy[j];
            }
            boot.push_back(safe_cos(a, c, d));
        }
        lo = quantile(boot, 0.025);
        hi = quantile(boot, 0.975);
    }
};

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <prompts.txt> <out.json> [--save logits.bin] [--ref truth.bin] [--ref2 quant-f32.bin]\n", argv[0]);
        return 1;
    }
    const char * save_path = nullptr;
    const char * ref_path = nullptr;
    const char * ref2_path = nullptr;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--save")) save_path = argv[i + 1];
        else if (!std::strcmp(argv[i], "--ref")) ref_path = argv[i + 1];
        else if (!std::strcmp(argv[i], "--ref2")) ref2_path = argv[i + 1];
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    if (ref2_path && !ref_path) { std::fprintf(stderr, "--ref2 needs --ref\n"); return 1; }
    const std::vector<std::string> prompts = read_prompts(argv[2]);
    if (prompts.empty()) { std::fprintf(stderr, "no prompts\n"); return 1; }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024;
    cp.n_batch = cp.n_ubatch = 1024;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "ctx failed\n"); return 3; }

    FILE * fsave = save_path ? std::fopen(save_path, "wb") : nullptr;
    FILE * fref = ref_path ? std::fopen(ref_path, "rb") : nullptr;
    FILE * fref2 = ref2_path ? std::fopen(ref2_path, "rb") : nullptr;
    if ((save_path && !fsave) || (ref_path && !fref) || (ref2_path && !fref2)) {
        std::fprintf(stderr, "cannot open a logits file\n");
        return 1;
    }

    double rr = 0, tt = 0, qq = 0, ll = 0, ql = 0;
    double rr_c = 0, tt_c = 0, qq_c = 0, ll_c = 0, ql_c = 0;
    double sq_rt = 0, sq_qq = 0, sq_ql = 0, sq_rq = 0;
    double rr_k = 0, tt_k = 0, qq_k = 0, ll_k = 0, ql_k = 0;
    double kl_t = 0, kl_q = 0, kl_l = 0, nll_x = 0, nll_r = 0, nll_q = 0;
    double h_x = 0, h_r = 0, h_q = 0;
    long long n_pos = 0, n_next = 0, top_t = 0, top_q = 0, top_l = 0, top5_t = 0, top5_l = 0;
    std::vector<double> pos_kl_t, pos_kl_l, pos_kl_q;
    std::vector<double> bin_kl_t(N_BINS), bin_kl_l(N_BINS), bin_kl_q(N_BINS), bin_n(N_BINS);
    std::vector<double> prompt_kl_t, prompt_kl_l;
    cos_parts parts_c;
    std::vector<float> r(n_vocab), q(n_vocab);
    std::vector<double> lx, lr, lq;
    std::vector<int> idx(n_vocab);

    for (const std::string & prompt : prompts) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_token> toks(1024);
        const int n = llama_tokenize(vocab, prompt.c_str(), (int) prompt.size(), toks.data(), 1024, true, false);
        if (n <= 0) { std::fprintf(stderr, "tokenize failed\n"); return 4; }
        toks.resize(n);
        llama_batch batch = llama_batch_init(n, 0, 1);
        for (int i = 0; i < n; i++) {
            batch.token[i] = toks[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = n;
        if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "decode failed\n"); return 5; }
        double p_kl_t = 0, p_kl_l = 0;
        for (int i = 0; i < n; i++) {
            const float * x = llama_get_logits_ith(ctx, i);
            if (fsave) std::fwrite(x, sizeof(float), n_vocab, fsave);
            if (!fref) continue;
            if (!read_row(fref, r) || (fref2 && !read_row(fref2, q))) {
                std::fprintf(stderr, "reference logits too short (different prompts or model?)\n");
                return 6;
            }
            const float * qb = fref2 ? q.data() : r.data();
            log_softmax(x, n_vocab, lx);
            log_softmax(r.data(), n_vocab, lr);
            const double klt = kl(lr, lx);
            kl_t += klt;
            h_x += entropy(lx);
            h_r += entropy(lr);
            const int ax = argmax(x, n_vocab), ar = argmax(r.data(), n_vocab);
            top_t += ax == ar;
            top5_t += rank_of(x, n_vocab, ar) < 5;
            const double mx = mean_of(x, n_vocab), mr = mean_of(r.data(), n_vocab), mq = mean_of(qb, n_vocab);
            double pq_c = 0, pl_c = 0, pql_c = 0;
            for (int v = 0; v < n_vocab; v++) {
                const double dt = (double) x[v] - r[v];
                rr += (double) r[v] * r[v];
                tt += dt * dt;
                const double rc = r[v] - mr, xc = x[v] - mx, qc = qb[v] - mq;
                const double dtc = xc - rc, dqc = qc - rc, dlc = xc - qc;
                rr_c += rc * rc;
                tt_c += dtc * dtc;
                sq_rt += dtc * rc;
                if (fref2) {
                    const double dq = (double) q[v] - r[v];
                    const double dl = (double) x[v] - q[v];
                    qq += dq * dq;
                    ll += dl * dl;
                    ql += dq * dl;
                    pq_c += dqc * dqc;
                    pl_c += dlc * dlc;
                    pql_c += dqc * dlc;
                    sq_qq += qc * qc;
                    sq_ql += dlc * qc;
                    sq_rq += dqc * rc;
                }
            }
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + TOPK, idx.end(), [&](int a, int b) { return r[a] > r[b]; });
            double kr = 0, kx = 0, kq = 0;
            for (int j = 0; j < TOPK; j++) { kr += r[idx[j]]; kx += x[idx[j]]; kq += qb[idx[j]]; }
            kr /= TOPK; kx /= TOPK; kq /= TOPK;
            for (int j = 0; j < TOPK; j++) {
                const int v = idx[j];
                const double rc = r[v] - kr, xc = x[v] - kx, qc = qb[v] - kq;
                rr_k += rc * rc;
                tt_k += (xc - rc) * (xc - rc);
                if (fref2) {
                    qq_k += (qc - rc) * (qc - rc);
                    ll_k += (xc - qc) * (xc - qc);
                    ql_k += (qc - rc) * (xc - qc);
                }
            }
            double klq = 0, kll = klt;
            if (fref2) {
                log_softmax(q.data(), n_vocab, lq);
                klq = kl(lr, lq);
                kll = kl(lq, lx);
                kl_q += klq;
                kl_l += kll;
                h_q += entropy(lq);
                const int aq = argmax(q.data(), n_vocab);
                top_q += aq == ar;
                top_l += ax == aq;
                top5_l += rank_of(x, n_vocab, aq) < 5;
                qq_c += pq_c;
                ll_c += pl_c;
                ql_c += pql_c;
                parts_c.add(pql_c, pq_c, pl_c);
            }
            pos_kl_t.push_back(klt);
            pos_kl_l.push_back(kll);
            pos_kl_q.push_back(klq);
            int b = N_BINS - 1;
            while (b > 0 && i < POS_BINS[b]) b--;
            bin_kl_t[b] += klt;
            bin_kl_l[b] += kll;
            bin_kl_q[b] += klq;
            bin_n[b] += 1;
            p_kl_t += klt;
            p_kl_l += kll;
            if (i + 1 < n) {
                nll_x -= lx[toks[i + 1]];
                nll_r -= lr[toks[i + 1]];
                if (fref2) nll_q -= lq[toks[i + 1]];
                n_next++;
            }
            n_pos++;
        }
        if (fref) {
            prompt_kl_t.push_back(p_kl_t / n);
            prompt_kl_l.push_back(p_kl_l / n);
        }
        llama_batch_free(batch);
    }
    if (fsave) std::fclose(fsave);

    FILE * fo = std::fopen(argv[3], "w");
    if (!fref) {
        std::fprintf(fo, "{\"prompts\":%zu}\n", prompts.size());
    } else {
        std::fprintf(fo, "{\"positions\":%lld,\"kl_total\":%.6g,\"top1_total\":%.6g,\"top5_total\":%.6g,\"rel_total\":%.6g,"
                         "\"rel_total_c\":%.6g,\"rel_total_topk\":%.6g,\"gain_total\":%.6g,"
                         "\"ppl\":%.6g,\"ppl_truth\":%.6g,\"entropy\":%.6g,\"entropy_truth\":%.6g",
                     n_pos, kl_t / n_pos, (double) top_t / n_pos, (double) top5_t / n_pos, std::sqrt(tt / rr),
                     std::sqrt(tt_c / rr_c), std::sqrt(tt_k / rr_k), rr_c > 0 ? sq_rt / rr_c : 0.0,
                     std::exp(nll_x / n_next), std::exp(nll_r / n_next), h_x / n_pos, h_r / n_pos);
        std::fprintf(fo, ",\"common_share_total\":%.6g", tt > 0 ? 1 - tt_c / tt : 0.0);
        std::vector<double> bt(N_BINS), bl(N_BINS), bq(N_BINS), lo(N_BINS);
        for (int b = 0; b < N_BINS; b++) {
            lo[b] = POS_BINS[b];
            bt[b] = bin_n[b] > 0 ? bin_kl_t[b] / bin_n[b] : 0;
            bl[b] = bin_n[b] > 0 ? bin_kl_l[b] / bin_n[b] : 0;
            bq[b] = bin_n[b] > 0 ? bin_kl_q[b] / bin_n[b] : 0;
        }
        std::fprintf(fo, ",\"kl_total_p50\":%.6g,\"kl_total_p90\":%.6g,\"kl_total_p99\":%.6g,\"kl_total_max\":%.6g",
                     quantile(pos_kl_t, 0.5), quantile(pos_kl_t, 0.9), quantile(pos_kl_t, 0.99), quantile(pos_kl_t, 1.0));
        put_array(fo, "pos_bins", lo);
        put_array(fo, "pos_bin_n", bin_n);
        put_array(fo, "pos_kl_total", bt);
        put_array(fo, "prompt_kl_total", prompt_kl_t);
        if (fref2) {
            const double rq = std::sqrt(qq / rr), rl = std::sqrt(ll / rr);
            const double rq_c = std::sqrt(qq_c / rr_c), rl_c = std::sqrt(ll_c / rr_c);
            double ci_lo = 0, ci_hi = 0;
            parts_c.ci(ci_lo, ci_hi);
            std::fprintf(fo, ",\"kl_quant\":%.6g,\"kl_lns\":%.6g,\"top1_quant\":%.6g,\"top1_lns\":%.6g,\"top5_lns\":%.6g,"
                             "\"rel_quant\":%.6g,\"rel_lns\":%.6g,\"cos_quant_lns\":%.6g,\"rel_quadrature\":%.6g,"
                             "\"rel_linear\":%.6g,\"ppl_quant\":%.6g,\"entropy_quant\":%.6g",
                         kl_q / n_pos, kl_l / n_pos, (double) top_q / n_pos, (double) top_l / n_pos,
                         (double) top5_l / n_pos, rq, rl, safe_cos(ql, qq, ll), std::sqrt(rq * rq + rl * rl), rq + rl,
                         std::exp(nll_q / n_next), h_q / n_pos);
            std::fprintf(fo, ",\"rel_quant_c\":%.6g,\"rel_lns_c\":%.6g,\"cos_quant_lns_c\":%.6g,"
                             "\"cos_quant_lns_c_lo\":%.6g,\"cos_quant_lns_c_hi\":%.6g,"
                             "\"rel_quant_topk\":%.6g,\"rel_lns_topk\":%.6g,\"cos_quant_lns_topk\":%.6g,"
                             "\"gain_quant\":%.6g,\"gain_lns\":%.6g,\"scale_share_lns\":%.6g",
                         rq_c, rl_c, parts_c.total(), ci_lo, ci_hi, std::sqrt(qq_k / rr_k), std::sqrt(ll_k / rr_k),
                         safe_cos(ql_k, qq_k, ll_k), rr_c > 0 ? sq_rq / rr_c : 0.0, sq_qq > 0 ? sq_ql / sq_qq : 0.0,
                         (sq_qq > 0 && ll_c > 0) ? sq_ql * sq_ql / (sq_qq * ll_c) : 0.0);
            std::fprintf(fo, ",\"common_share_quant\":%.6g,\"common_share_lns\":%.6g",
                         qq > 0 ? 1 - qq_c / qq : 0.0, ll > 0 ? 1 - ll_c / ll : 0.0);
            std::fprintf(fo, ",\"kl_lns_p50\":%.6g,\"kl_lns_p90\":%.6g,\"kl_lns_p99\":%.6g,\"kl_lns_max\":%.6g",
                         quantile(pos_kl_l, 0.5), quantile(pos_kl_l, 0.9), quantile(pos_kl_l, 0.99),
                         quantile(pos_kl_l, 1.0));
            put_array(fo, "pos_kl_lns", bl);
            put_array(fo, "pos_kl_quant", bq);
            put_array(fo, "prompt_kl_lns", prompt_kl_l);
        }
        std::fprintf(fo, "}\n");
    }
    std::fclose(fo);
    if (fref) std::fclose(fref);
    if (fref2) std::fclose(fref2);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
