# Version 2: swapped, small changes

Same net, same math, same XOR. The difference is every hardcoded 2 from [version 1](../v1) got swapped for a name, so the body can grow.

## What changed

* Every hardcoded 2 is now a named size at the top:

```c
#define INPUTS  2   // wires coming into the hidden layer
#define HIDDEN  4   // cells in the hidden organ
#define OUTPUTS 1   // cells in the output organ
```

  Change those three lines and the whole body resizes.

* Hidden cells get `weights[INPUTS]`, output cells get `weights[HIDDEN]`. One handler per wire coming in, same rule from my quiz answer in version 1. Since the two kinds of cells now hold a different number of weights, theyre two structs (`HiddenNeuron`, `OutputNeuron`) instead of one `Neuron`.
* `activate` takes the weights and bias directly, so the same routine works for hidden AND output cells.
* The output organ can hold more than one cell now. XOR only needs 1, but MNIST needs 10 (one per digit).
* Hidden blame now adds up its share from EVERY output it feeds, not just one. Still computed BEFORE the output weights change.
* 4 hidden cells instead of 2.

## Did the swap break anything

Tested on the same 30 random seeds as version 1:

| hidden cells | stuck |
|---|---|
| 2 | 8 / 30 |
| 4 | 0 / 30 |

With `HIDDEN 2` its stuck on the exact same 8 seeds as version 1, so the swap didnt change the math. With 4 hidden cells it never gets stuck, more cells means more ways out of the valley.

## Build and run

```
gcc -Wall -Wextra -o mlp_v2 mlp_v2.c -lm
./mlp_v2
```

What it prints (seed 7):

```
epoch     0  loss 1.09499
epoch  2000  loss 0.00910
...
epoch 18000  loss 0.00058

after training:
0 XOR 0 = 0.006  (want 0)
0 XOR 1 = 0.989  (want 1)
1 XOR 0 = 0.989  (want 1)
1 XOR 1 = 0.016  (want 0)
```

## Testing myself

**Q:** is the output neurons weights array sized with `INPUTS` or `HIDDEN`?

**My answer:** INPUTS, because hidden is too in between... no wait, hidden is more recent, the answer is HIDDEN. (almost mistake, kept here on purpose)

**Checked:** HIDDEN. The output neuron only listens to the layer right before it, the raw inputs stop at the hidden layer.

## Lessons Learned

* Hardcoded numbers spread everywhere are a trap. Name the sizes once at the top and everything follows.
* Each organ only listens to the organ right before it. Thats what sizes its weights.
* Too few hidden cells and the net falls into a valley (local minimum) it cant climb out of. 2 got stuck 8/30 times, 4 got stuck 0/30.

## Status

Works. Learns XOR every time on all 30 seeds. The engine is done, scaling it to MNIST is just changing the three sizes and writing a loader, thats [version 3](../v3).
