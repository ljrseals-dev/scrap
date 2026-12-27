#pragma once
#include <string>
#include <vector>
#include <unordered_map>

class Tokenizer {
public:
    bool load(const std::string& tokenizer_json_path);
    std::vector<int> encode(const std::string& text);
    std::string decode(const std::vector<int>& ids);
    int vocab_size() const { return (int)id_to_tok_.size(); }

private:
    std::unordered_map<std::string, int> tok_to_id_;
    std::vector<std::string> id_to_tok_;
    std::unordered_map<std::string, int> merge_rank_;
};
