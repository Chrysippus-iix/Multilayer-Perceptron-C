#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// the sizes, change these three lines and the whole body resizes
#define INPUTS  2   // wires coming into the hidden layer
#define HIDDEN  4   // cells in the hidden organ
#define OUTPUTS 1   // cells in the output organ

// a hidden cell, one weight per input wire (its handlers) plus its bias
typedef struct {
    double weights[INPUTS];
    double bias;
} HiddenNeuron;

// an output cell, it only listens to the hidden layer, so one weight per hidden cell
typedef struct {
    double weights[HIDDEN];
    double bias;
} OutputNeuron;

// the body, both organs in order
typedef struct {
    HiddenNeuron hidden[HIDDEN];
    OutputNeuron output[OUTPUTS];
} Network;

// small random number between -1 and 1 for starting weights
double random_weight(void) {
    return ((double)rand() / RAND_MAX) * 2.0 - 1.0;
}

// the squash, crush any number into 0..1
double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// one cells full routine: start at bias, add weighted inputs, squash
// takes the weights and bias directly so it works for hidden AND output cells
double activate(const double weights[], double bias, const double inputs[], int num_inputs) {
    double sum = bias;
    for (int i = 0; i < num_inputs; i++) {
        sum += inputs[i] * weights[i];
    }
    return sigmoid(sum);
}

// give every weight and bias a random starting value
void init_network(Network *net) {
    for (int j = 0; j < HIDDEN; j++) {
        for (int i = 0; i < INPUTS; i++) {
            net->hidden[j].weights[i] = random_weight();
        }
        net->hidden[j].bias = random_weight();
    }
    for (int k = 0; k < OUTPUTS; k++) {
        for (int j = 0; j < HIDDEN; j++) {
            net->output[k].weights[j] = random_weight();
        }
        net->output[k].bias = random_weight();
    }
}

// forward pass, inputs go in, guesses come out
// hidden_outputs gets filled so backprop can use it after
void forward(Network *net, const double inputs[INPUTS],
             double hidden_outputs[HIDDEN], double guesses[OUTPUTS]) {
    for (int j = 0; j < HIDDEN; j++) {
        hidden_outputs[j] = activate(net->hidden[j].weights, net->hidden[j].bias,
                                     inputs, INPUTS);
    }
    for (int k = 0; k < OUTPUTS; k++) {
        guesses[k] = activate(net->output[k].weights, net->output[k].bias,
                              hidden_outputs, HIDDEN);
    }
}

// backprop, pass the blame backward and nudge every weight
void backprop(Network *net, const double inputs[INPUTS], const double hidden_outputs[HIDDEN],
              const double guesses[OUTPUTS], const double targets[OUTPUTS], double rate) {

    // output cells get blamed first
    double out_blame[OUTPUTS];
    for (int k = 0; k < OUTPUTS; k++) {
        double g = guesses[k];
        out_blame[k] = (g - targets[k]) * g * (1 - g);
    }

    // hidden cells get their share from EVERY output cell they feed,
    // computed BEFORE the output weights change
    double hidden_blame[HIDDEN];
    for (int j = 0; j < HIDDEN; j++) {
        double share = 0;
        for (int k = 0; k < OUTPUTS; k++) {
            share += out_blame[k] * net->output[k].weights[j];
        }
        double h = hidden_outputs[j];
        hidden_blame[j] = share * h * (1 - h);
    }

    // nudge the output cells
    for (int k = 0; k < OUTPUTS; k++) {
        for (int j = 0; j < HIDDEN; j++) {
            net->output[k].weights[j] -= rate * out_blame[k] * hidden_outputs[j];
        }
        net->output[k].bias -= rate * out_blame[k];
    }

    // nudge the hidden cells
    for (int j = 0; j < HIDDEN; j++) {
        for (int i = 0; i < INPUTS; i++) {
            net->hidden[j].weights[i] -= rate * hidden_blame[j] * inputs[i];
        }
        net->hidden[j].bias -= rate * hidden_blame[j];
    }
}

int main(void) {

    // the 4 XOR rows, inputs and the right answer
    double data[4][INPUTS]     = { {0, 0}, {0, 1}, {1, 0}, {1, 1} };
    double targets[4][OUTPUTS] = { {0},    {1},    {1},    {0}    };

    Network net;
    srand(7);              // fixed seed so every run is the same
    init_network(&net);

    double rate = 0.5;     // learning rate, size of each tiny step
    int epochs = 20000;    // how many full passes over the 4 rows
    double hidden_outputs[HIDDEN];
    double guesses[OUTPUTS];

    // the training loop: forward, loss, backprop, over and over
    for (int e = 0; e < epochs; e++) {
        double total_loss = 0;
        for (int r = 0; r < 4; r++) {
            forward(&net, data[r], hidden_outputs, guesses);
            for (int k = 0; k < OUTPUTS; k++) {
                double diff = targets[r][k] - guesses[k];
                total_loss += diff * diff;
            }
            backprop(&net, data[r], hidden_outputs, guesses, targets[r], rate);
        }
        if (e % 2000 == 0) {
            printf("epoch %5d  loss %.5f\n", e, total_loss);
        }
    }

    // test it, run each row forward and show the guess
    printf("\nafter training:\n");
    for (int r = 0; r < 4; r++) {
        forward(&net, data[r], hidden_outputs, guesses);
        printf("%.0f XOR %.0f = %.3f  (want %.0f)\n",
               data[r][0], data[r][1], guesses[0], targets[r][0]);
    }

    return 0;
}
