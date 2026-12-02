# Version 1: original, raw manual version

The first one that worked. A neural net that learns XOR, written by hand, and every size in it is a hardcoded 2.

## The problem

XOR: two inputs, the answer is 1 only when theyre different.

| a | b | want |
|---|---|------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The body: 2 inputs, 2 hidden cells, 1 output cell.

## How its built (cell, organ, body)

* `Neuron` is the cell, it holds `weights[]` and a `bias`, its permanent memory
* `Layer` is the organ, an array of neurons
* `Network` is the body, the layers stacked in order
* the inputs are NOT stored, they pass through each run

The two helper functions:
* `sigmoid(x)` is the squash, uses `exp()` from math.h, output always between 0 and 1. Still insane to me that math.h just HAS that built in, i dont implement e^x myself, i just wrap the formula around it
* `activate(neuron, inputs)` is one neurons full routine: start at the bias, add each input times its weight in a loop, then call sigmoid on the last line

Then the pieces, in the order they hand off to each other:
1. **Forward pass**: push the inputs through the body til a guess pops out. The hidden cells run `activate`, their outputs become the INPUTS to the output cell, the output cell runs `activate` and thats the guess (0..1). Same routine repeated layer after layer.
2. **Loss**: how wrong was the guess, `(target - guess)` squared. Squaring kills the sign and punishes big misses harder. Training is making this number shrink.
3. **Backprop**: passing the blame backward. The output cell gets blamed first, its the closest to the mistake. The hidden cells get a SHARE of the blame, sized by their weight to the output. The slope of sigmoid is just `s * (1 - s)`, it reuses the output i already have.
4. The catch: compute the hidden blame BEFORE changing the output weights, so you blame the weights that actually made the mistake.
5. Every weight does `-= rate * blame * its input`, thats the roll downhill step. `rate` is the learning rate, how big each tiny step is.
6. **Training loop**: forward, loss, backprop, over the 4 XOR rows, 20000 times.

## Build and run

```
gcc -Wall -Wextra -o mlp_v1 mlp_v1.c -lm
./mlp_v1
```

The `-lm` at the end matters, without it `exp()` wont link (its the math library).

What it prints (seed 7, so every run is the same):

```
epoch     0  loss 1.09943
epoch  2000  loss 0.01014
...
epoch 18000  loss 0.00061

after training:
0 XOR 0 = 0.011  (want 0)
0 XOR 1 = 0.989  (want 1)
1 XOR 0 = 0.989  (want 1)
1 XOR 1 = 0.014  (want 0)
```

Loss goes from 1.10 down to 0.0006 and the guesses land right next to the answers.

## What was wrong with it

* With only 2 hidden cells it gets STUCK on 8 out of 30 random seeds. Thats a local minimum, the random start drops it in a valley it cant climb out of.
* Every size is a hardcoded 2, spread all over the code. The output organ only uses `neurons[0]`. To grow anything (more hidden cells, more outputs, MNIST) i would have to hunt down every 2 by hand.

Both of those are what [version 2](../v2) fixes.

## Testing myself

I used AI to quiz me, question then my answer, mistakes kept on purpose.

**Q:** the output neuron has `weights[2]`. If the hidden layer grows to 4 neurons, how many weights does the output neuron need, and why?

**My answer:** it needs double that, 4. It needs a counterweight, they cant be left hanging, it would be like leaving a possibility hanging in the air. Theres an expectation of handing off, at some point there must be a handler. Each wire that goes into a neuron needs one weight (its handler).

**Checked:** 4 is right, and the handler part is the real reason. Its not "double", it just happens to be double here. 7 hidden neurons would mean 7 weights.

## Lessons Learned

* A neural net is cells, organs and a body. Neuron struct, layer array, network struct.
* Each wire into a neuron needs one weight, its handler. Thats how you size every weights array.
* Sigmoid squashes any number into 0..1, and its smooth slope is the gradient training rolls down.
* Blame the weights that made the mistake: hidden blame first, then change the output weights.
* Too few hidden cells and the net can fall into a valley it cant climb out of.

## Status

Works. Learns XOR with seed 7, stuck on 8 out of 30 seeds. Kept as is on purpose, its the raw first version. [Version 2](../v2) is the cleaned up one.
