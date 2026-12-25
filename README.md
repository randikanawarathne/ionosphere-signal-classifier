# Ionosphere signal classifier

A small neural network that sorts radar signals into two groups, *good* and *bad*, from 34 numbers per signal. Built with TensorFlow and Keras.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/randikanawarathne/ionosphere-signal-classifier/blob/main/ionosphere.ipynb)

A good signal shows structure in the ionosphere. A bad one passed straight through it.

## Results

On 70 held-out signals that the network never saw in training:

| Measure | Score |
|---|---|
| Accuracy | 94.3% (66 of 70) |
| Good signals found | 95.6% |
| Bad signals found | 92.0% |

Ten rounds of cross-validation on the training signals, compared with simpler choices:

| Model | Accuracy | Bad signals found |
|---|---|---|
| Always answer "good" | 64.3% | 0% |
| Logistic regression | 86.6% ± 3.4% | 70.5% |
| **Neural network** | **93.8% ± 3.1%** | **86.5%** |

## How it works

1. Removes the one duplicate signal, so the same signal cannot sit in both training and test data.
2. Holds back a fifth of the signals and uses them once, at the end.
3. Learns the scaling from training data only.
4. Trains two hidden layers (32 and 16 units) with dropout.

## Run it

Open it in Colab with the button above and choose *Runtime > Run all*. Or on your computer, with a Python version that TensorFlow supports:

```sh
pip install -r requirements.txt
jupyter notebook ionosphere.ipynb
```

It takes about a minute without a GPU.

## Limits

- The dataset has 351 signals, so one test signal moves accuracy by more than a percentage point.
- Every signal comes from one radar station in the 1980s. Nothing here shows it would work on another radar.
- Results can shift slightly between TensorFlow versions and machines.

## Data

[Ionosphere](https://archive.ics.uci.edu/dataset/52/ionosphere) by V. Sigillito, S. Wing, L. Hutton and K. Baker (1989), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `ionosphere.data` is the unchanged original file.
