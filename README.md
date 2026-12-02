# Multilayer Perceptron in C

A neural network built from scratch in C, no libraries besides math.h, trained with backpropagation. It starts by learning XOR and grows into reading handwritten digits (MNIST).

## Foreword

Jeez, more math. Everything in here i had already studied, but now its in code. I cant remember all the syntax but i see what its doing, and honestly the syntax isnt the hard part. The hard part is the handoff, it jumps a lot from component to component. Understanding isnt hard, getting lost is easy. Theres many formulas and math already worked out for you, but keeping track of where you are is on you.

The way i see it, the structs are almost like cells. A neuron is the cell, it lives in a struct (the organ, a layer), and the layers live in another struct (the full body, the network). And everything the training does to reduce uncertainty is almost like shedding doubt. Shedding hair, shedding skin, getting rid of outliers, pruning a little more on each iteration.

It is currently december 2026, and same as my other repos im using AI to assist me as i reason through what im trying to accomplish.

## ⚠️SMALL DISCLAIMER

Im very forgetful, i have terrible memory, so throughout the process i documented a lot in my own words using analogies. So you'll see a lot of comments in the code and a [notes file](notes.md), its just part of my process, kinda.

Also, the AI part came last, not first. Long before translating any of this into code with AI, i went through these learning resources to get an idea and work out the key concepts by pen and paper in my personal notebook:

* [3Blue1Brown, But what is a neural network?](https://youtu.be/aircAruvnKk)
* [Second video lesson on neural networks](https://youtu.be/8sppbuAFQZw)
* [A Survey on Brain-inspired Deep Learning via Predictive Coding](https://arxiv.org/html/2308.07870v2)
* [Brain-inspired learning in artificial neural networks: a review](https://arxiv.org/abs/2305.11252) ([PDF](https://arxiv.org/pdf/2305.11252))

I also talked about all these things with Director Luis Vicente at the time, at PUPR San Juan, in my university class CECS 6000 Computer Science & Engineering Problem Solution. Linear equations, gradients, functions, the same stuff you see in physics too. Weird, but cool.

## Where i got really lost

Not the math itself, i had done it on paper. It was keeping track. Structure, then forward pass, then loss, then backprop, then the training loop, and each piece hands its output to the next one. Its easy to lose which piece youre standing in, so i had to write down where i was and where i was going next, like a map.

The sigmoid part is insane to me, how the math.h header just HAS the exponential function built in. I dont implement e^x myself, the library already has it sitting there, i just wrap the formula around it. Wild.

And backprop, passing the blame backward. The output cell gets blamed first because its closest to the mistake, then the hidden cells get a share of that blame sized by how strong their connection to the output was. The part that caught me: you have to compute the hidden blame BEFORE changing the output weights, so you blame the weights that actually made the mistake.

## Versions

Each version lives in its own folder with its own README. Im adding them one at a time.

* [`v1/`](v1) **Version 1: original, raw manual version.** The first working one. Learns XOR, but every size is a hardcoded 2, and with only 2 hidden cells it gets stuck on 8 out of 30 random starts.
* [`v2/`](v2) **Version 2: swapped, small changes.** Every hardcoded 2 swapped for a name (`INPUTS`, `HIDDEN`, `OUTPUTS`), 4 hidden cells, and the output layer can hold more than one cell. Stuck on 0 out of 30 random starts.
* [`v3/`](v3) **Version 3: MNIST, reading handwritten digits.** The same engine scaled up to 784 / 32 / 10, plus a loader for the MNIST files. 95.41% on the 10000 test digits after 5 epochs.

Coming next:
* Version 4: graphical interface done by AI

## Build

Each version is a single C file, all you need is a C compiler. Go into its folder and:

```
gcc -Wall -Wextra -o mlp_v1 mlp_v1.c -lm
./mlp_v1
```

Same for version 2, just swap in `mlp_v2.c`. The `-lm` at the end matters, without it `exp()` wont link (its the math library).

On Windows the same commands work with gcc from [MSYS2](https://www.msys2.org) or inside WSL.

Version 3 needs the MNIST files in a `data` folder first, and builds with `-O2` so its fast. [Its README](v3#getting-the-data) has the download links and the exact steps.

Every version folder has its own README with its build command and what it prints when it runs.

## Status

Versions 1 and 2 learn XOR. Version 3 reads handwritten digits, 95.41% right on the real MNIST test set. Version 4 is written and getting cleaned up before it goes in.
