#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <cctype>

struct STEntry {
    std::string dtype;        // "BF16", "F16", "F32"
    std::vector<int64_t> shape;
    uint64_t data_begin;      // absolute offset in file
    uint64_t data_end;
};

class SafetensorsFile {
public:
    bool open(const std::string& path) {
        path_ = path;
        file_.open(path, std::ios::binary);
        if (!file_) return false;
        uint64_t header_len = 0;
        file_.read(reinterpret_cast<char*>(&header_len), 8);
        if (!file_) return false;
        std::string header(header_len, '\0');
        file_.read(header.data(), header_len);
        if (!file_) return false;
        data_start_ = 8 + header_len;

        // Parse header JSON with a tiny hand-rolled scanner (no nlohmann dep here
        // to keep this header self-contained; the model loader uses nlohmann for config.json).
        parse_header(header);
        return true;
    }

    const STEntry* find(const std::string& name) const {
        auto it = entries_.find(name);
        return it == entries_.end() ? nullptr : &it->second;
    }

    // Read tensor bytes into a host buffer
    bool read(const STEntry& e, void* dst, size_t bytes) {
        if (bytes != e.data_end - e.data_begin) return false;
        file_.seekg(static_cast<std::streamoff>(e.data_begin));
        file_.read(reinterpret_cast<char*>(dst), bytes);
        return file_.gcount() == (std::streamsize)bytes;
    }

    const std::string& path() const { return path_; }
    const std::unordered_map<std::string, STEntry>& entries() const { return entries_; }

private:
    std::ifstream file_;
    std::string path_;
    uint64_t data_start_ = 0;
    std::unordered_map<std::string, STEntry> entries_;

    void parse_header(const std::string& h) {
        // Extremely small JSON scanner: expects {"name":{"dtype":"BF16","shape":[...],"data_offsets":[a,b]}, ...}
        size_t i = 0;
        auto skip_ws = [&] { while (i < h.size() && (h[i]==' '||h[i]=='\n'||h[i]=='\t'||h[i]=='\r')) ++i; };
        auto read_string = [&]() -> std::string {
            if (h[i] != '"') return {};
            ++i; size_t start = i;
            while (i < h.size() && h[i] != '"') {
                if (h[i] == '\\') ++i; // skip escape
                ++i;
            }
            std::string s = h.substr(start, i - start);
            ++i;
            return s;
        };
        skip_ws(); if (i >= h.size() || h[i] != '{') return; ++i;
        while (i < h.size()) {
            skip_ws();
            if (h[i] == '}') break;
            if (h[i] == ',') { ++i; continue; }
            std::string name = read_string();
            skip_ws(); if (i >= h.size() || h[i] != ':') break; ++i;
            skip_ws(); if (i >= h.size() || h[i] != '{') break; ++i;

            STEntry e;
            while (i < h.size()) {
                skip_ws(); if (h[i] == '}') { ++i; break; }
                if (h[i] == ',') { ++i; continue; }
                std::string key = read_string();
                skip_ws(); if (i >= h.size() || h[i] != ':') break; ++i;
                skip_ws();
                if (key == "dtype") {
                    e.dtype = read_string();
                } else if (key == "shape") {
                    ++i; // [
                    while (i < h.size() && h[i] != ']') {
                        skip_ws();
                        if (h[i] == ',') { ++i; continue; }
                        size_t s = i;
                        while (i < h.size() && (isdigit(static_cast<unsigned char>(h[i])) || h[i]=='-')) ++i;
                        e.shape.push_back(std::stoll(h.substr(s, i - s)));
                    }
                    ++i; // ]
                } else if (key == "data_offsets") {
                    ++i; // [
                    uint64_t a = 0, b = 0;
                    skip_ws();
                    size_t s = i; while (i < h.size() && isdigit(static_cast<unsigned char>(h[i]))) ++i;
                    a = std::stoull(h.substr(s, i - s));
                    skip_ws(); if (h[i] == ',') ++i;
                    skip_ws();
                    s = i; while (i < h.size() && isdigit(static_cast<unsigned char>(h[i]))) ++i;
                    b = std::stoull(h.substr(s, i - s));
                    ++i; // ]
                    e.data_begin = data_start_ + a;
                    e.data_end   = data_start_ + b;
                } else {
                    // skip unknown value
                    if (h[i] == '"') { read_string(); }
                    else { while (i < h.size() && h[i]!=',' && h[i]!='}') ++i; }
                }
            }
            entries_[name] = std::move(e);
        }
    }
};
