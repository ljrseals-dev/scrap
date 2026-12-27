#include "server.h"
#include "httplib.h"
#include <nlohmann/json.hpp>
#include <thread>
#include <sstream>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>

using json = nlohmann::json;

static std::string gen_id() {
    static int c = 0;
    return "chatcmpl-" + std::to_string(++c);
}

static int sample_token(const std::vector<float>& logits, float temperature, float top_p) {
    if (temperature <= 0.0f) {
        return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    // Softmax with temperature
    float maxl = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(logits.size());
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp((logits[i] - maxl) / temperature);
        sum += probs[i];
    }
    for (auto& p : probs) p /= sum;

    // Top-p nucleus
    std::vector<size_t> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return probs[a] > probs[b]; });
    float cum = 0.0f;
    std::vector<size_t> keep;
    for (size_t i : idx) { cum += probs[i]; keep.push_back(i); if (cum >= top_p) break; }
    float total = 0.0f;
    for (size_t i : keep) total += probs[i];
    static std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, total);
    float r = dist(rng), acc = 0.0f;
    for (size_t i : keep) { acc += probs[i]; if (r <= acc) return (int)i; }
    return (int)keep.back();
}

Server::Server(Model& m, Tokenizer& t, int port) : model_(m), tok_(t), port_(port) {}

void Server::run() {
    httplib::Server svr;

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"status":"ok","routes":["/v1/chat/completions","/v1/models"]})",
                        "application/json");
    });

    svr.Get("/v1/models", [](const httplib::Request&, httplib::Response& res) {
        json j = {{"object","list"},{"data",{{{"id","local"},{"object","model"}}}}};
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
        auto body = json::parse(req.body);
        auto msgs = body.at("messages");
        bool stream = body.value("stream", false);
        int max_tokens = body.value("max_tokens", 256);
        float temperature = body.value("temperature", 0.7f);
        float top_p = body.value("top_p", 0.9f);

        // Flatten messages into a prompt (Qwen chat template simplified)
        std::string prompt;
        for (auto& m : msgs)
            prompt += "<|im_start|>" + m.at("role").get<std::string>() + "\n"
                    + m.at("content").get<std::string>() + "<|im_end|>\n";
        prompt += "<|im_start|>assistant\n";

        auto ids = tok_.encode(prompt);
        model_.reset_kv();

        if (!stream) {
            std::vector<int> out_ids;
            int pos = (int)ids.size();
            // Prefill: run forward on all prompt tokens except last
            for (size_t i = 0; i + 1 < ids.size(); ++i)
                model_.forward(ids[i], (int)i);
            int cur = ids.empty() ? 0 : ids.back();
            for (int i = 0; i < max_tokens; ++i) {
                auto logits = model_.forward(cur, pos++);
                int next = sample_token(logits, temperature, top_p);
                out_ids.push_back(next);
                cur = next;
                if (next == 151645) break; // <|im_end|>
            }
            json resp = {
                {"id", gen_id()}, {"object","chat.completion"},
                {"choices", {{{"index",0},{"message",{{"role","assistant"},
                              {"content", tok_.decode(out_ids)}}},{"finish_reason","stop"}}}}
            };
            res.set_content(resp.dump(), "application/json");
            return;
        }

        // SSE streaming
        res.set_header("Content-Type", "text/event-stream");
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider("text/event-stream",
            [this, ids, max_tokens, temperature, top_p](size_t, httplib::DataSink& sink) mutable {
                int pos = (int)ids.size();
                // Prefill
                for (size_t i = 0; i + 1 < ids.size(); ++i)
                    model_.forward(ids[i], (int)i);
                int cur = ids.empty() ? 0 : ids.back();
                for (int i = 0; i < max_tokens; ++i) {
                    auto logits = model_.forward(cur, pos++);
                    int next = sample_token(logits, temperature, top_p);
                    cur = next;
                    std::string piece = tok_.decode({next});
                    json chunk = {
                        {"id", gen_id()}, {"object","chat.completion.chunk"},
                        {"choices", {{{"index",0},{"delta",{{"content", piece}}},
                                      {"finish_reason", nullptr}}}}
                    };
                    std::string sse = "data: " + chunk.dump() + "\n\n";
                    sink.write(sse.data(), sse.size());
                    if (next == 151645) break;
                }
                std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return true;
            });
    });

    svr.listen("0.0.0.0", port_);
}
