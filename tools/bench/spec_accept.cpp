// spec-accept: how often a draft model's greedy token equals the target model's,
// to size speculative decoding before building it.
//
//   spec-accept <target.gguf> <draft.gguf> <prompts.txt> [--gen N] [--eos a,b,...]
//
// prompts.txt: one prompt per line as space-separated token ids (e.g. from
// llama-tokenize --ids). For each prompt the target generates up to N greedy
// tokens S (stopping at an EOS id); the draft is then run on prompt + S and its
// greedy prediction at every position is compared with S. With greedy
// verification, a cycle with k draft tokens emits (number of leading matches,
// at most k) + 1 tokens, so the match sequence gives the tokens per cycle for
// every k exactly. Also prints the median step time of both models.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include "engine.h"

namespace {

int argmax(const std::vector<float>& v) {
    return (int)(std::max_element(v.begin(), v.end()) - v.begin());
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

double nowMs() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: spec-accept <target.gguf> <draft.gguf> <prompts.txt> [--gen N] [--eos a,b]\n");
        return 2;
    }
    int gen = 256;
    std::vector<int> eos;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--gen" && i + 1 < argc) gen = std::atoi(argv[++i]);
        else if (a == "--eos" && i + 1 < argc) {
            std::stringstream ss(argv[++i]);
            std::string t;
            while (std::getline(ss, t, ',')) eos.push_back(std::atoi(t.c_str()));
        }
    }
    std::vector<std::vector<int>> prompts;
    {
        std::ifstream f(argv[3]);
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            std::vector<int> ids;
            int id;
            while (ss >> id) ids.push_back(id);
            if (!ids.empty()) prompts.push_back(ids);
        }
    }
    if (prompts.empty()) { std::fprintf(stderr, "no prompts\n"); return 2; }

    // 1. Target: greedy continuation of every prompt.
    std::vector<std::vector<int>> outs;
    std::vector<double> t_target;
    {
        friday::EngineOptions o;
        o.model_path = argv[1];
        o.max_ctx = 2048;
        friday::Engine eng(o);
        std::vector<float> logits(eng.vocabSize());
        for (const auto& p : prompts) {
            eng.prefill(p.data(), (int)p.size(), 0, logits.data());
            std::vector<int> s;
            int next = argmax(logits);
            for (int k = 0; k < gen; ++k) {
                s.push_back(next);
                if (std::find(eos.begin(), eos.end(), next) != eos.end()) break;
                const double t0 = nowMs();
                eng.step(next, (int)(p.size() + k), logits.data());
                t_target.push_back(nowMs() - t0);
                next = argmax(logits);
            }
            outs.push_back(s);
        }
    }
    // 2. Draft: teacher-forced on prompt + S.
    std::vector<std::vector<char>> match;
    std::vector<double> t_draft;
    {
        friday::EngineOptions o;
        o.model_path = argv[2];
        o.max_ctx = 2048;
        friday::Engine eng(o);
        std::vector<float> logits(eng.vocabSize());
        for (size_t i = 0; i < prompts.size(); ++i) {
            const auto& p = prompts[i];
            const auto& s = outs[i];
            eng.prefill(p.data(), (int)p.size(), 0, logits.data());
            std::vector<char> m;
            for (size_t k = 0; k < s.size(); ++k) {
                m.push_back(argmax(logits) == s[k]);
                if (k + 1 == s.size()) break;
                const double t0 = nowMs();
                eng.step(s[k], (int)(p.size() + k), logits.data());
                t_draft.push_back(nowMs() - t0);
            }
            match.push_back(m);
        }
    }
    // 3. Report.
    size_t total = 0, agree = 0;
    for (size_t i = 0; i < match.size(); ++i) {
        size_t a = 0;
        for (char c : match[i]) a += c;
        total += match[i].size();
        agree += a;
        std::printf("prompt %zu: %zu tokens, draft agrees on %.1f%%\n", i, match[i].size(),
                    100.0 * a / std::max<size_t>(1, match[i].size()));
    }
    std::printf("all: %zu tokens, agreement %.1f%%\n", total, 100.0 * agree / std::max<size_t>(1, total));
    std::printf("step time: target %.2f ms, draft %.2f ms (median)\n", median(t_target), median(t_draft));
    for (int k = 1; k <= 8; ++k) {
        size_t cycles = 0, emitted = 0;
        for (const auto& m : match) {
            size_t pos = 0;
            while (pos < m.size()) {
                size_t j = 0;
                while (j < (size_t)k && pos + j < m.size() && m[pos + j]) ++j;
                const size_t e = std::min(j + 1, m.size() - pos);
                emitted += e;
                pos += e;
                ++cycles;
            }
        }
        std::printf("k=%d: %.2f tokens per verification\n", k, (double)emitted / std::max<size_t>(1, cycles));
    }
    return 0;
}
