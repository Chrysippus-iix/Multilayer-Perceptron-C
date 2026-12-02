# neural net in C, my notes as i go

## where my head is at
- jeez more math. everything ive studied already, but now in code. i cant
  remember all the syntax but i kinda see what its doing. i do understand the
  syntax, but the handoff jumps a lot from component to component.
- understanding isnt hard, getting lost is easy. theres many formulas and math
  already done, but keeping track is up to me. gotta write down where i am and
  where im going next, some sort of map. im gonna make a separate map file for
  the conceptual pieces.
- everything thats being done to reduce uncertainty is almost like shedding
  doubt. shedding hair, shedding skin, getting rid of outliers, pruning on each
  iteration.
- these structs are almost like cells. a cell is the neuron, living in a struct
  (the organ), then another struct (the full body).
- ive seen all this before and practiced it by pen and paper, using books,
  youtube, and my university class CECS 6000 Computer Science & Engineering
  Problem Solution, where i also talked about all these things with Director
  Luis Vicente at the time. linear equations, gradients, functions, the same
  stuff you see in physics too. weird, but cool.
- sigmoid part is insane to me, how the math.h header just HAS all that
  function built in (exp). i dont implement e^x myself, the library already
  has it sitting there, i just wrap the formula around it. wild.

## structure (cell -> organ -> body)
- Neuron = the cell, holds weights[] + bias (its permanent memory)
- Layer  = the organ, an array of neurons
- Network = the body, the layers stacked in order
- inputs are NOT stored, they pass through each run

## the two helper functions
- sigmoid(x) = the squash, uses exp() from math.h, output always between 0 and 1
- activate(neuron, inputs) = one neurons full routine:
  start at bias, add each input*weight in a loop, then call sigmoid at the end
- activate CALLS sigmoid on its last line

## forward pass
- push inputs through the body til a guess pops out
- hidden layer runs activate on each neuron -> its outputs
- those outputs become the INPUTS to the output layer
- output neuron runs activate -> final guess (0..1)
- same neuron routine repeated layer after layer

## loss
- how wrong was the guess: (target - guess) squared
- squaring kills the sign and punishes big misses harder
- training = making this number shrink

## backprop (passing the blame backward)
- output neuron gets blamed first, its the closest to the mistake
- hidden neurons get a SHARE of the blame, sized by their weight to the output
- slope of sigmoid is just s * (1 - s), reuses the output i already have
- compute hidden blame BEFORE changing output weights (blame the weights that made the mistake)
- every weight does -= rate * blame * its input, thats the roll downhill step
- rate = learning rate, how big each tiny step is
- repeat thousands of times over the 4 XOR rows and it learns

## where it stands right now
- v1 (mlp_v1.c) runs and learns XOR with seed 7: loss 1.10 -> 0.0006 over 20000 epochs
- final guesses: 0.011, 0.989, 0.989, 0.014 (want 0, 1, 1, 0)
- BUT with only 2 hidden neurons it gets STUCK on 8 out of 30 random seeds
- thats a local minimum, the random start drops it in a valley it cant climb out of
- build needs -lm at the end or exp() wont link (math library)

## testing myself (using AI to quiz me, question then my answer)

Q: the output neuron has weights[2] right now. if the hidden layer grows to 4
   neurons, how many weights does the output neuron need, and why?

my answer: it needs double that, 4. it needs a counterweight, they cant be left
hanging, it would be like leaving a possibility hanging in the air. even
emulations need and want to account for most outcomes, calculations, or
"possibilities". sounds out of place and extreme but look, theres an
expectation of handing off, at some point there must be a handler. each wire
that goes into a neuron needs one weight (its handler).

checked: 4 is right. the clean reason is the handler part: one weight per wire
coming in. 4 hidden neurons = 4 wires = 4 weights. its not really "double", it
just happens to be double here. 7 hidden neurons would mean 7 weights.

Q: the output neurons weights array, is it sized with INPUTS or HIDDEN?

my answer: INPUTS, because hidden is too in between... no wait, hidden is more
recent, the answer is HIDDEN. (almost mistake, kept here on purpose)

checked: HIDDEN. the output neuron only listens to the layer right before it.
the raw inputs stop at the hidden layer.

## the size swap (done)
- every hardcoded 2 is now a named size at the top: INPUTS, HIDDEN, OUTPUTS
- hidden cells get weights[INPUTS], output cells get weights[HIDDEN]
  (one handler per wire coming in, same rule from my quiz answer)
- output organ can hold more than one cell now, which MNIST needs (10 digits)
- hidden blame now adds up its share from EVERY output it feeds, not just one
- tested on 30 random seeds:
  HIDDEN=2 -> stuck on 8/30 (same as before, so the swap didnt change the math)
  HIDDEN=4 -> stuck on 0/30
- old hardcoded version kept as v1/mlp_v1.c

## next
- MNIST: change the defines to 784 / 32 / 10
- write a loader that reads the MNIST binary files into arrays
- the only real new work is the loader, the engine is done
