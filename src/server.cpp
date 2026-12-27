#include "server.h"
#include "httplib.h"
#include <nlohmann/json.hpp>
#include <thread>
#include <sstream>

using json = nlohmann::json;

static std::string gen_id() {
    static int c = 0;
    return "chatcmpl-" + std::to_string(++c);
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

        // Flatten messages into a prompt (Qwen chat template simplified)
        std::string prompt;
        for (auto& m : msgs)
            prompt += "<|im_start|>" + m.at("role").get<std::string>() + "\n"
                    + m.at("content").get<std::string>() + "<|im_end|>\n";
        prompt += "<|im_start|>assistant\n";

        auto ids = tok_.encode(prompt);

        if (!stream) {
            std::vector<int> out_ids;
            int pos = (int)ids.size();
            for (int i = 0; i < max_tokens; ++i) {
                auto logits = model_.forward(ids.empty()?0:ids.back(), pos++);
                int next = 0;
                float best = -1e30f;
                for (int v = 0; v < (int)logits.size(); ++v)
                    if (logits[v] > best) { best = logits[v]; next = v; }
                out_ids.push_back(next);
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
            [this, ids, max_tokens](size_t, httplib::DataSink& sink) mutable {
                int pos = (int)ids.size();
                for (int i = 0; i < max_tokens; ++i) {
                    auto logits = model_.forward(ids.empty()?0:ids.back(), pos++);
                    int next = 0; float best = -1e30f;
                    for (int v = 0; v < (int)logits.size(); ++v)
                        if (logits[v] > best) { best = logits[v]; next = v; }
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
