#include "tokenizer.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <cstdint>
#include <cstdio>

using json = nlohmann::json;

bool Tokenizer::load(const std::string& path) {
    std::ifstream f(path);
    if (!f) return false;
    json j; f >> j;

    // vocab
    const auto& vocab = j.at("model").at("vocab");
    id_to_tok_.resize(vocab.size());
    for (auto& [k, v] : vocab.items()) {
        int id = v.get<int>();
        if (id >= (int)id_to_tok_.size()) id_to_tok_.resize(id + 1);
        id_to_tok_[id] = k;
        tok_to_id_[k] = id;
    }

    // merges
    const auto& merges = j.at("model").at("merges");
    int rank = 0;
    for (const auto& m : merges) {
        std::string s;
        if (m.is_string()) s = m.get<std::string>();
        else if (m.is_array()) s = m[0].get<std::string>() + " " + m[1].get<std::string>();
        merge_rank_[s] = rank++;
    }
    return true;
}

static std::vector<std::string> split_bytes(const std::string& s) {
    std::vector<std::string> out;
    for (unsigned char c : s) out.emplace_back(1, (char)c);
    return out;
}

std::vector<int> Tokenizer::encode(const std::string& text) {
    // Byte-level BPE: start with single bytes, merge by lowest rank
    auto syms = split_bytes(text);
    while (syms.size() > 1) {
        int best_rank = INT32_MAX, best_i = -1;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string key = syms[i] + " " + syms[i+1];
            auto it = merge_rank_.find(key);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second; best_i = (int)i;
            }
        }
        if (best_i < 0) break;
        syms[best_i] = syms[best_i] + syms[best_i+1];
        syms.erase(syms.begin() + best_i + 1);
    }
    std::vector<int> ids;
    for (auto& s : syms) {
        auto it = tok_to_id_.find(s);
        if (it != tok_to_id_.end()) ids.push_back(it->second);
        else {
            // Fallback: byte-level tokens in Qwen use <0xNN> form
            for (unsigned char c : s) {
                char buf[16]; snprintf(buf, sizeof buf, "<0x%02X>", c);
                auto bt = tok_to_id_.find(buf);
                if (bt != tok_to_id_.end()) ids.push_back(bt->second);
            }
        }
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<int>& ids) {
    std::string out;
    for (int id : ids) if (id >= 0 && id < (int)id_to_tok_.size()) out += id_to_tok_[id];
    return out;
}
