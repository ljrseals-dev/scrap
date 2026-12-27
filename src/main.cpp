#include "cuda_ctx.h"
#include "model.h"
#include "tokenizer.h"
#include "server.h"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: scrap <model_dir> <port>\n";
        return 1;
    }
    std::string dir = argv[1];
    int port = std::stoi(argv[2]);

    try {
        CudaCtx ctx(0);
        cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
        std::cout << "GPU: " << prop.name
                  << "  VRAM: " << prop.totalGlobalMem / (1024*1024) << " MiB\n";

        Tokenizer tok;
        if (!tok.load(dir + "/tokenizer.json")) {
            std::cerr << "Failed to load tokenizer.json\n"; return 1;
        }

        Model model;
        if (!model.load(dir, ctx)) {
            std::cerr << "Failed to load model config\n"; return 1;
        }

        std::cout << "Model loaded. Serving on http://0.0.0.0:" << port
                  << "  (OpenAI-compatible /v1)\n";
        Server srv(model, tok, port);
        srv.run();
    } catch (const std::exception& e) {
        std::cerr << "Fatal: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
