#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// the cell, holds its own weights and bias
typedef struct {
    double weights[2];
    double bias;
} Neuron;

// the organ, a group of neurons
typedef struct {
    Neuron neurons[2];
} Layer;

// the body, layers stacked in order
typedef struct {
    Layer hidden;   // 2 neurons
    Layer output;   // 1 neuron (only neurons[0] is used)
} Network;

// small random number between -1 and 1 for starting weights
double random_weight(void) {
    return ((double)rand() / RAND_MAX) * 2.0 - 1.0;
}

// the squash, crush any number into 0..1
double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// one neurons full routine: start at bias, add weighted inputs, squash
double activate(Neuron n, double inputs[], int num_inputs) {
    double sum = n.bias;
    for (int i = 0; i < num_inputs; i++) {
        sum += inputs[i] * n.weights[i];
    }
    return sigmoid(sum);
}

// give every weight and bias a random starting value
void init_network(Network *net) {
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 2; i++) {
            net->hidden.neurons[j].weights[i] = random_weight();
        }
        net->hidden.neurons[j].bias = random_weight();
    }
    for (int j = 0; j < 2; j++) {
        net->output.neurons[0].weights[j] = random_weight();
    }
    net->output.neurons[0].bias = random_weight();
}

// forward pass, inputs go in, a guess comes out
// hidden_outputs gets filled so backprop can use it after
double forward(Network *net, double inputs[2], double hidden_outputs[2]) {
    for (int j = 0; j < 2; j++) {
        hidden_outputs[j] = activate(net->hidden.neurons[j], inputs, 2);
    }
    return activate(net->output.neurons[0], hidden_outputs, 2);
}

// backprop, pass the blame backward and nudge every weight
void backprop(Network *net, double inputs[2], double hidden_outputs[2],
              double guess, double target, double rate) {

    // output neuron gets blamed first
    double out_blame = (guess - target) * guess * (1 - guess);

    // hidden neurons get their share, BEFORE output weights change
    double hidden_blame[2];
    for (int j = 0; j < 2; j++) {
        double h = hidden_outputs[j];
        hidden_blame[j] = out_blame * net->output.neurons[0].weights[j] * h * (1 - h);
    }

    // nudge the output neuron
    for (int j = 0; j < 2; j++) {
        net->output.neurons[0].weights[j] -= rate * out_blame * hidden_outputs[j];
    }
    net->output.neurons[0].bias -= rate * out_blame;

    // nudge the hidden neurons
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 2; i++) {
            net->hidden.neurons[j].weights[i] -= rate * hidden_blame[j] * inputs[i];
        }
        net->hidden.neurons[j].bias -= rate * hidden_blame[j];
    }
}

int main(void) {

    // the 4 XOR rows, inputs and the right answer
    double data[4][2]  = { {0, 0}, {0, 1}, {1, 0}, {1, 1} };
    double targets[4]  = {  0,      1,      1,      0     };

    Network net;
    srand(7);              // fixed seed so every run is the same
    init_network(&net);

    double rate = 0.5;     // learning rate, size of each tiny step
    int epochs = 20000;    // how many full passes over the 4 rows
    double hidden_outputs[2];

    // the training loop: forward, loss, backprop, over and over
    for (int e = 0; e < epochs; e++) {
        double total_loss = 0;
        for (int r = 0; r < 4; r++) {
            double guess = forward(&net, data[r], hidden_outputs);
            double diff = targets[r] - guess;
            total_loss += diff * diff;
            backprop(&net, data[r], hidden_outputs, guess, targets[r], rate);
        }
        if (e % 2000 == 0) {
            printf("epoch %5d  loss %.5f\n", e, total_loss);
        }
    }

    // test it, run each row forward and show the guess
    printf("\nafter training:\n");
    for (int r = 0; r < 4; r++) {
        double guess = forward(&net, data[r], hidden_outputs);
        printf("%.0f XOR %.0f = %.3f  (want %.0f)\n",
               data[r][0], data[r][1], guess, targets[r]);
    }

    return 0;
}
