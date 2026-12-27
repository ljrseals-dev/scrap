#pragma once
#include "model.h"
#include "tokenizer.h"

class Server {
public:
    Server(Model& m, Tokenizer& t, int port);
    void run();
private:
    Model& model_; Tokenizer& tok_; int port_;
};
