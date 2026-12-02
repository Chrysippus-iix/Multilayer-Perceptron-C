#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// the sizes, same three lines as v2, just bigger numbers now
#define INPUTS  784  // one wire per pixel, a 28x28 image flattened into a row
#define HIDDEN  32   // cells in the hidden organ
#define OUTPUTS 10   // one output cell per digit, 0 through 9

// where the MNIST files live, unzipped
#define TRAIN_IMAGES "data/train-images-idx3-ubyte"
#define TRAIN_LABELS "data/train-labels-idx1-ubyte"
#define TEST_IMAGES  "data/t10k-images-idx3-ubyte"
#define TEST_LABELS  "data/t10k-labels-idx1-ubyte"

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

// a whole MNIST file loaded into memory
// pixels stay as raw bytes (0..255) to save memory, 60000 images as doubles would be ~376MB
typedef struct {
    int count;
    unsigned char *pixels;   // count * INPUTS bytes, image after image
    unsigned char *labels;   // count bytes, the right digit for each image
} Dataset;

// random number between -scale and +scale
// with 784 wires coming in, weights have to start SMALL or the sums blow up
// and sigmoid flattens out at the edges where the slope is ~0 and nothing learns
double random_weight(double scale) {
    return (((double)rand() / RAND_MAX) * 2.0 - 1.0) * scale;
}

// the squash, crush any number into 0..1
double sigmoid(double x) {
    return 1.0 / (1.0 + exp(-x));
}

// one cells full routine: start at bias, add weighted inputs, squash
double activate(const double weights[], double bias, const double inputs[], int num_inputs) {
    double sum = bias;
    for (int i = 0; i < num_inputs; i++) {
        sum += inputs[i] * weights[i];
    }
    return sigmoid(sum);
}

// MNIST stores its numbers big endian (most significant byte first)
// so read 4 bytes and stitch them together by hand
int read_be_int(FILE *f, int *out) {
    unsigned char b[4];
    if (fread(b, 1, 4, f) != 4) return 0;
    *out = (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3];
    return 1;
}

// read one images file and its labels file into a Dataset
// returns 1 if it worked, 0 if anything is off
int load_dataset(const char *image_path, const char *label_path, Dataset *d) {
    FILE *fi = fopen(image_path, "rb");
    FILE *fl = fopen(label_path, "rb");
    if (!fi || !fl) {
        fprintf(stderr, "cant open %s or %s\n", image_path, label_path);
        if (fi) fclose(fi);
        if (fl) fclose(fl);
        return 0;
    }

    // images header: magic 2051, count, rows, cols
    int magic, count, rows, cols;
    if (!read_be_int(fi, &magic) || magic != 2051 ||
        !read_be_int(fi, &count) || !read_be_int(fi, &rows) || !read_be_int(fi, &cols) ||
        rows * cols != INPUTS) {
        fprintf(stderr, "%s doesnt look like an MNIST images file\n", image_path);
        fclose(fi); fclose(fl);
        return 0;
    }

    // labels header: magic 2049, count, and it has to match the images count
    int lmagic, lcount;
    if (!read_be_int(fl, &lmagic) || lmagic != 2049 ||
        !read_be_int(fl, &lcount) || lcount != count) {
        fprintf(stderr, "%s doesnt match %s\n", label_path, image_path);
        fclose(fi); fclose(fl);
        return 0;
    }

    d->count  = count;
    d->pixels = malloc((size_t)count * INPUTS);
    d->labels = malloc((size_t)count);
    if (!d->pixels || !d->labels ||
        fread(d->pixels, 1, (size_t)count * INPUTS, fi) != (size_t)count * INPUTS ||
        fread(d->labels, 1, (size_t)count, fl) != (size_t)count) {
        fprintf(stderr, "couldnt read all the data out of %s\n", image_path);
        free(d->pixels); free(d->labels);
        fclose(fi); fclose(fl);
        return 0;
    }

    fclose(fi);
    fclose(fl);
    return 1;
}

// turn image number n into the 784 doubles the net eats, scaled from 0..255 to 0..1
void get_inputs(const Dataset *d, int n, double inputs[INPUTS]) {
    const unsigned char *p = d->pixels + (size_t)n * INPUTS;
    for (int i = 0; i < INPUTS; i++) {
        inputs[i] = p[i] / 255.0;
    }
}

// the right answer as 10 outputs: all 0 except a 1 at the correct digit
// label 3 -> {0,0,0,1,0,0,0,0,0,0}, called "one hot"
void get_targets(const Dataset *d, int n, double targets[OUTPUTS]) {
    for (int k = 0; k < OUTPUTS; k++) targets[k] = 0;
    targets[d->labels[n]] = 1;
}

// the nets answer: whichever of the 10 output cells is most fired up
int best_guess(const double guesses[OUTPUTS]) {
    int best = 0;
    for (int k = 1; k < OUTPUTS; k++) {
        if (guesses[k] > guesses[best]) best = k;
    }
    return best;
}

// give every weight and bias a small random starting value
// scale is 1/sqrt(wires coming in), so a cell with 784 inputs starts way smaller
// than a cell with 32 inputs and neither one starts squashed flat
void init_network(Network *net) {
    double hidden_scale = 1.0 / sqrt(INPUTS);
    double output_scale = 1.0 / sqrt(HIDDEN);
    for (int j = 0; j < HIDDEN; j++) {
        for (int i = 0; i < INPUTS; i++) {
            net->hidden[j].weights[i] = random_weight(hidden_scale);
        }
        net->hidden[j].bias = 0;
    }
    for (int k = 0; k < OUTPUTS; k++) {
        for (int j = 0; j < HIDDEN; j++) {
            net->output[k].weights[j] = random_weight(output_scale);
        }
        net->output[k].bias = 0;
    }
}

// forward pass, same as v2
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

// backprop, same as v2
void backprop(Network *net, const double inputs[INPUTS], const double hidden_outputs[HIDDEN],
              const double guesses[OUTPUTS], const double targets[OUTPUTS], double rate) {

    double out_blame[OUTPUTS];
    for (int k = 0; k < OUTPUTS; k++) {
        double g = guesses[k];
        out_blame[k] = (g - targets[k]) * g * (1 - g);
    }

    double hidden_blame[HIDDEN];
    for (int j = 0; j < HIDDEN; j++) {
        double share = 0;
        for (int k = 0; k < OUTPUTS; k++) {
            share += out_blame[k] * net->output[k].weights[j];
        }
        double h = hidden_outputs[j];
        hidden_blame[j] = share * h * (1 - h);
    }

    for (int k = 0; k < OUTPUTS; k++) {
        for (int j = 0; j < HIDDEN; j++) {
            net->output[k].weights[j] -= rate * out_blame[k] * hidden_outputs[j];
        }
        net->output[k].bias -= rate * out_blame[k];
    }

    for (int j = 0; j < HIDDEN; j++) {
        for (int i = 0; i < INPUTS; i++) {
            net->hidden[j].weights[i] -= rate * hidden_blame[j] * inputs[i];
        }
        net->hidden[j].bias -= rate * hidden_blame[j];
    }
}

// draw image number n in the terminal, darker pixel = denser character
// skips every other row so the 28x28 doesnt look stretched tall
void print_digit(const Dataset *d, int n) {
    const char *shades = " .:-=+*#%@";
    const unsigned char *p = d->pixels + (size_t)n * INPUTS;
    for (int r = 0; r < 28; r += 2) {
        for (int c = 0; c < 28; c++) {
            putchar(shades[p[r * 28 + c] * 9 / 255]);
        }
        putchar('\n');
    }
}

// run the whole test set forward, count how many it gets right
double accuracy(Network *net, const Dataset *d) {
    double inputs[INPUTS], hidden_outputs[HIDDEN], guesses[OUTPUTS];
    int correct = 0;
    for (int n = 0; n < d->count; n++) {
        get_inputs(d, n, inputs);
        forward(net, inputs, hidden_outputs, guesses);
        if (best_guess(guesses) == d->labels[n]) correct++;
    }
    return 100.0 * correct / d->count;
}

int main(void) {

    Dataset train, test;
    if (!load_dataset(TRAIN_IMAGES, TRAIN_LABELS, &train)) return 1;
    if (!load_dataset(TEST_IMAGES, TEST_LABELS, &test)) {
        free(train.pixels); free(train.labels);
        return 1;
    }
    printf("loaded %d training images, %d test images\n", train.count, test.count);

    // static because the network is ~200KB, too fat to sit on the stack comfortably
    static Network net;
    srand(7);
    init_network(&net);

    double rate = 0.1;     // smaller steps than XOR, way more data per epoch
    int epochs = 5;        // each epoch is all 60000 images once

    // shuffle order each epoch so the net doesnt memorize the sequence
    int *order = malloc(sizeof(int) * train.count);
    if (!order) {
        free(train.pixels); free(train.labels);
        free(test.pixels);  free(test.labels);
        return 1;
    }
    for (int n = 0; n < train.count; n++) order[n] = n;

    double inputs[INPUTS], targets[OUTPUTS], hidden_outputs[HIDDEN], guesses[OUTPUTS];

    for (int e = 0; e < epochs; e++) {

        for (int n = train.count - 1; n > 0; n--) {
            int r = rand() % (n + 1);
            int tmp = order[n]; order[n] = order[r]; order[r] = tmp;
        }

        double total_loss = 0;
        for (int s = 0; s < train.count; s++) {
            int n = order[s];
            get_inputs(&train, n, inputs);
            get_targets(&train, n, targets);
            forward(&net, inputs, hidden_outputs, guesses);
            for (int k = 0; k < OUTPUTS; k++) {
                double diff = targets[k] - guesses[k];
                total_loss += diff * diff;
            }
            backprop(&net, inputs, hidden_outputs, guesses, targets, rate);
        }

        printf("epoch %d  avg loss %.4f  test accuracy %.2f%%\n",
               e + 1, total_loss / train.count, accuracy(&net, &test));
    }

    // show a few test images so a human can SEE what the net is doing
    printf("\nsome test images and what the net guessed:\n");
    for (int s = 0; s < 5; s++) {
        int n = rand() % test.count;
        get_inputs(&test, n, inputs);
        forward(&net, inputs, hidden_outputs, guesses);
        int g = best_guess(guesses);
        printf("\n");
        print_digit(&test, n);
        printf("net says %d, real answer %d  %s\n",
               g, test.labels[n], g == test.labels[n] ? "(right)" : "(WRONG)");
    }

    free(order);
    free(train.pixels); free(train.labels);
    free(test.pixels);  free(test.labels);
    return 0;
}
