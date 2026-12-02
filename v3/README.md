# Version 3: MNIST, reading handwritten digits

The same engine as [version 2](../v2), scaled up to read handwritten digits. Honestly i just plugged in MNIST and thats mostly it. The engine was already done in v2, the only real new work here is the loader that reads the MNIST files.

## MNIST in simple words

**What is MNIST?**
A dataset, which is a ready made collection of examples people use to train and test AI. MNIST is one specific dataset that comes in its own file format (called IDX): 4 files, two with the pictures and two with the answers, one pair for training and one pair for testing.

Basically its photos of handwritten numbers, 0 to 9, written by real people. 70000 of them, each one a small 28x28 grayscale picture. Every picture comes with a label that says which number it is.

**Why do we feed it to the net?**
To teach it to read handwriting. The net starts out knowing nothing, its weights are random, so it just guesses. By seeing thousands of pictures together with their right answers, it slowly learns what each number looks like. Nobody tells it what a 7 looks like, it figures it out from the examples.

**How do we feed it in?**
1. Download the 4 MNIST files and put them in a `data` folder (steps below).
2. Run the program. It reads the files by itself and does the rest:
   * every picture becomes 784 numbers, one per pixel, 0 = empty, 1 = full ink
   * those go into the net, the net guesses a number
   * it checks the label, sees how wrong it was, and backprop fixes the weights a tiny bit
   * it does that for all 60000 training pictures, 5 times over. Each full pass is called an **epoch**

**What do we do then?**
Nothing, just watch. It takes a few seconds.

**What do we get back?**
* After each epoch, a score: how many of the 10000 test pictures it got right. Those are pictures it NEVER trained on, so the score shows it really learned to read, not just memorized. It ends around 95%.
* At the end it draws a few test pictures right in the terminal with characters, and next to each one it says what it guessed and if it was right.

## Getting the data

MNIST isnt in this repo (its ~55MB), you download it once. Four files:

* [train-images-idx3-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz) (60000 training images)
* [train-labels-idx1-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz) (their answers)
* [t10k-images-idx3-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz) (10000 test images)
* [t10k-labels-idx1-ubyte.gz](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz) (their answers)

If those links ever die, the same files are on GitHub: [fgnt/mnist](https://github.com/fgnt/mnist).

They come zipped (`.gz`), unzip them and put them in a folder called `data` next to `mlp_v3_mnist.c`, so it looks like this:

```
v3/
  mlp_v3_mnist.c
  data/
    train-images-idx3-ubyte
    train-labels-idx1-ubyte
    t10k-images-idx3-ubyte
    t10k-labels-idx1-ubyte
```

The names have to match exactly, no `.gz` at the end and no `(1)` from downloading twice.

**Windows:** download the four with the links above, then unzip each one with [7-Zip](https://www.7-zip.org) (right click, 7-Zip, Extract Here) and move them into `data`.

**Linux / Mac / WSL / MSYS2:** this does all of it:

```
mkdir data && cd data
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  curl -O https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz && gunzip $f.gz
done
cd ..
```

## Build and run

```
gcc -O2 -o mlp_v3 mlp_v3_mnist.c -lm
./mlp_v3
```

Run it from inside the `v3` folder, it looks for `data/` right where you are. On Windows, build it with gcc from [MSYS2](https://www.msys2.org) or inside WSL, same commands.

`-O2` makes it a lot faster, theres 60000 images per epoch. The whole run (5 epochs) takes a few seconds.

If it says `cant open data/train-images-idx3-ubyte or data/train-labels-idx1-ubyte`, the files arent where it expects: theyre still `.gz`, the folder isnt called `data`, a name got a `(1)` added, or you ran it from a different folder.

What it prints on the real MNIST (seed 7):

```
loaded 60000 training images, 10000 test images
epoch 1  avg loss 0.1876  test accuracy 93.62%
epoch 2  avg loss 0.1008  test accuracy 94.35%
epoch 3  avg loss 0.0853  test accuracy 94.98%
epoch 4  avg loss 0.0764  test accuracy 95.22%
epoch 5  avg loss 0.0698  test accuracy 95.41%
```

Then a few test digits drawn in the terminal, like this one it got wrong:

```
            #%%%%%%***:
               *%%-
            :*%%%
          :%%%%%%%+
        +%%%%###=%%%.
        =+.     .%%%.
              -#%%#
     -#.  .##%%#-
     -%%%%%%-:

net says 3, real answer 5  (WRONG)
```

## What changed from v2 (the technical part)

* The three sizes, same three lines as v2, just bigger numbers now:

```c
#define INPUTS  784  // one wire per pixel, a 28x28 image flattened into a row
#define HIDDEN  32   // cells in the hidden organ
#define OUTPUTS 10   // one output cell per digit, 0 through 9
```

* **The loader.** MNIST comes as binary files: a big endian header (a magic number, how many images, rows, columns), then the raw bytes. It reads all 60000 training images and 10000 test images into memory.
* Pixels stay as raw bytes (0..255) to save memory. 60000 images as doubles would be ~376MB. They only get turned into 0..1 right before going into the net.
* **One hot targets.** Each label becomes 10 targets, all 0 except the right digit. A 3 becomes `{0,0,0,1,0,0,0,0,0,0}`.
* **The answer is the loudest output cell.** Whichever of the 10 fires hardest is the guess.
* **Small starting weights**, 1/sqrt of the wires coming in. With 784 wires coming in, normal size weights make the sums blow up, sigmoid goes flat and nothing learns.
* **Shuffled every epoch**, so the net doesnt memorize the order.
* A smaller learning rate (0.1), way more data per epoch than XOR.
* At the end it draws a few test digits right in the terminal with characters (darker pixel, denser character) and prints what the net guessed next to the real answer, so you can actually SEE it working.

## Lessons Learned

* Once the sizes have names, scaling up is just changing three numbers. The engine from v2 didnt change.
* With 784 wires coming in, starting weights have to be small or the sums blow up and nothing learns.
* Keeping the data as bytes instead of doubles is the difference between ~47MB and ~376MB.

## Status

Works on the real MNIST. 95.41% on the 10000 test images after 5 epochs, it gets about 459 of them wrong.
