// Memorisation test: a small conv net must drive the loss on one fixed batch
// of random inputs with fixed random labels well below its starting value.
// Exercises forward, backward and the weight update of conv, maxpool,
// connected and softmax layers (cuDNN paths when built with GPU=1 CUDNN=1).
#include "darknet.h"
#include <stdio.h>
#include <stdlib.h>

int main(void)
{
#ifndef GPU
    gpu_index = -1;
#endif
    srand(1234);
    network *net = load_network("tests/overfit.cfg", 0, 0);
    int b = net->batch, in = net->inputs, k = 4, i, j, iters = 300;

    data d = {0};
    d.X = make_matrix(b, in);
    d.y = make_matrix(b, k);
    for(i = 0; i < b; ++i){
        for(j = 0; j < in; ++j) d.X.vals[i][j] = rand_uniform(-1, 1);
        d.y.vals[i][rand() % k] = 1;
    }

    float first = 0, last = 0;
    for(i = 0; i < iters; ++i){
        float loss = train_network(net, d);
        if(i == 0) first = loss;
        if(i >= iters - 10) last += loss / 10;
        if(i % 50 == 0) printf("iter %3d loss %f\n", i, loss);
    }
    printf("first %f last10avg %f ratio %f\n", first, last, last / first);
    if(!(last < 0.5f * first)){
        printf("FAIL: loss did not fall below half of its start\n");
        return 1;
    }
    printf("PASS\n");
    return 0;
}
