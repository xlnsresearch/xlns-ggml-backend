#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

static const int POSITION_BINS = 16, DECADES = 9, PER_DECADE = 4;

struct score {
    double kl = 0, nll_run = 0, nll_ref = 0;
    int top1 = 0;
};

static double log_sum_exp(const float * x, int n, float mx) {
    double s = 0;
    for (int i = 0; i < n; i++) s += std::exp((double) (x[i] - mx));
    return mx + std::log(s);
}

static score compare(const float * run, const float * ref, int n, int next) {
    const int a = (int) (std::max_element(run, run + n) - run);
    const int b = (int) (std::max_element(ref, ref + n) - ref);
    const double zr = log_sum_exp(run, n, run[a]), zf = log_sum_exp(ref, n, ref[b]);
    score s;
    for (int i = 0; i < n; i++) {
        const double lf = ref[i] - zf;
        s.kl += std::exp(lf) * (lf - (run[i] - zr));
    }
    s.top1 = a == b;
    if (next >= 0) {
        s.nll_run = zr - run[next];
        s.nll_ref = zf - ref[next];
    }
    return s;
}

int main(int argc, char ** argv) {
    if (argc != 10 || (std::strcmp(argv[8], "--save") && std::strcmp(argv[8], "--ref"))) {
        std::fprintf(stderr, "usage: %s <model.gguf> <text> <out.jsonl> <window> <windows> <first> <count> --save|--ref <logits.bin>\n", argv[0]);
        return 1;
    }
    const int window = std::atoi(argv[4]), windows = std::atoi(argv[5]), first = std::atoi(argv[6]), count = std::atoi(argv[7]);
    const bool save = !std::strcmp(argv[8], "--save");
    std::ifstream in(argv[2], std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.empty() || window < 2 || windows < 2 || first < 0 || first + count > windows) {
        std::fprintf(stderr, "bad arguments or empty text\n");
        return 1;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "load failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const bool bos = llama_vocab_get_add_bos(vocab);

    std::vector<llama_token> all(text.size() + 16);
    const int total = llama_tokenize(vocab, text.c_str(), (int) text.size(), all.data(), (int) all.size(), false, false);
    const int body = window - (bos ? 1 : 0);
    if (total < (long long) windows * body) { std::fprintf(stderr, "text too short: %d tokens\n", total); return 4; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = window;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "ctx failed\n"); return 3; }

    FILE * logits = std::fopen(argv[9], save ? "wb" : "rb");
    FILE * out = std::fopen(argv[3], "w");
    if (!logits || !out) { std::fprintf(stderr, "cannot open the output files\n"); return 1; }
    std::vector<float> ref(save ? 0 : (size_t) window * n_vocab);
    llama_batch batch = llama_batch_init(window, 0, 1);

    for (int w = first; w < first + count; w++) {
        const size_t begin = (size_t) ((long long) (total - body) * w / (windows - 1));
        std::vector<llama_token> toks;
        if (bos) toks.push_back(llama_vocab_bos(vocab));
        toks.insert(toks.end(), all.begin() + begin, all.begin() + begin + body);
        llama_memory_clear(llama_get_memory(ctx), true);
        for (int i = 0; i < window; i++) {
            batch.token[i] = toks[i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = window;
        if (llama_decode(ctx, batch) != 0) { std::fprintf(stderr, "decode failed\n"); return 5; }
        std::vector<const float *> run(window);
        for (int i = 0; i < window; i++) run[i] = llama_get_logits_ith(ctx, i);
        if (save) {
            for (int i = 0; i < window; i++) {
                if (std::fwrite(run[i], sizeof(float), n_vocab, logits) != (size_t) n_vocab) { std::fprintf(stderr, "short write\n"); return 6; }
            }
            continue;
        }
        if (std::fread(ref.data(), sizeof(float), ref.size(), logits) != ref.size()) { std::fprintf(stderr, "reference logits too short\n"); return 6; }
        std::vector<score> scores(window);
        std::vector<std::thread> pool;
        const int threads = 6;
        for (int t = 0; t < threads; t++) {
            pool.emplace_back([&, t] {
                for (int i = t; i < window; i += threads) {
                    scores[i] = compare(run[i], ref.data() + (size_t) i * n_vocab, n_vocab, i + 1 < window ? toks[i + 1] : -1);
                }
            });
        }
        for (auto & t : pool) t.join();
        score s;
        std::vector<double> by_position(POSITION_BINS), hits(POSITION_BINS);
        std::vector<int> spread(DECADES * PER_DECADE);
        for (int i = 0; i < window; i++) {
            const int b = i * POSITION_BINS / window;
            by_position[b] += scores[i].kl * POSITION_BINS / window;
            hits[b] += (double) scores[i].top1 * POSITION_BINS / window;
            const int d = (int) std::floor((std::log10(std::max(scores[i].kl, 1e-12)) + 7) * PER_DECADE);
            spread[std::min(std::max(d, 0), DECADES * PER_DECADE - 1)]++;
        }
        for (const score & x : scores) {
            s.kl += x.kl;
            s.nll_run += x.nll_run;
            s.nll_ref += x.nll_ref;
            s.top1 += x.top1;
        }
        if (!std::isfinite(s.kl) || !std::isfinite(s.nll_run)) { std::fprintf(stderr, "non-finite logits\n"); return 7; }
        std::fprintf(out, "{\"window\":%d,\"positions\":%d,\"kl\":%.9g,\"top1\":%.9g,\"nll\":%.9g,\"nll_ref\":%.9g", w, window,
                     s.kl / window, (double) s.top1 / window, s.nll_run / (window - 1), s.nll_ref / (window - 1));
        std::fprintf(out, ",\"kl_by_position\":[");
        for (int b = 0; b < POSITION_BINS; b++) std::fprintf(out, "%s%.5g", b ? "," : "", by_position[b]);
        std::fprintf(out, "],\"top1_by_position\":[");
        for (int b = 0; b < POSITION_BINS; b++) std::fprintf(out, "%s%.5g", b ? "," : "", hits[b]);
        std::fprintf(out, "],\"kl_spread\":[");
        for (size_t b = 0; b < spread.size(); b++) std::fprintf(out, "%s%d", b ? "," : "", spread[b]);
        std::fprintf(out, "]}\n");
    }
    llama_batch_free(batch);
    if (std::fclose(logits) != 0 || std::fclose(out) != 0) { std::fprintf(stderr, "write failed\n"); return 6; }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
