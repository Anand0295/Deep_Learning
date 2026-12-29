# Deep Learning & Neural Networks: Fundamentals


## What You Will Learn

* What Deep Learning is and why it matters today
* Why traditional Machine Learning has limits
* How a neural network is built: neurons, layers, weights, bias, and activation functions
* How a perceptron works, from inputs to output
* How forward propagation calculates a prediction
* Training terms: iteration, epoch, batch, and learning rate
* The Perceptron Learning Rule, with random starting weights and a full step-by-step example

---

## 1. Introduction to Deep Learning

### 1.1 AI, Machine Learning, and Deep Learning

The easiest way to remember these three terms is as nested circles: **Artificial Intelligence (AI)** is the outer circle, **Machine Learning (ML)** sits inside AI, and **Deep Learning (DL)** sits inside ML.

| Term | Simple Meaning | Example |
| :--- | :--- | :--- |
| **Artificial Intelligence (AI)** | Making machines behave in a smart way | Chess program, voice assistant |
| **Machine Learning (ML)** | Machines learn patterns from data instead of fixed human-written rules | Spam filter, house price prediction |
| **Deep Learning (DL)** | Machine learning using neural networks with many layers | Face recognition, language translation, chatbots |

### 1.2 What is Deep Learning?

* **Deep Learning** teaches computers to learn from large amounts of data using artificial neural networks with many layers.
* The computer discovers important patterns (**features**) automatically—a human does not have to describe them manually.
* **Example:** Shown thousands of cat photos, a model learns ears, whiskers, eyes, and fur on its own without rules like *"a cat has pointed ears"*.

### 1.3 Why is it Called "Deep"?

* **Deep** refers to the number of hidden layers in the network.
* Each layer learns increasingly complex representations—a **hierarchy of features**:
  1. **Early layers** detect simple patterns (edges and lines).
  2. **Middle layers** combine edges into shapes (eyes, noses, mouths).
  3. **Final layers** combine shapes into complete objects (a face).

### 1.4 Why is Deep Learning Popular Now?

Although the first perceptron was built in **1958**, deep learning became practical recently due to three factors:

* **Big Data:** Huge volumes of images, text, audio, and video from the internet, phones, and sensors.
* **Powerful Hardware:** GPUs and TPUs perform millions of parallel calculations.
* **Better Algorithms & Tools:** Improved activations (like ReLU), better optimization methods, and open libraries like TensorFlow and PyTorch.

### 1.5 Real-World Applications

| Area | Examples |
| :--- | :--- |
| **Images & Video** | Face unlock, medical scan analysis, photo tagging, self-driving cars |
| **Speech & Audio** | Voice assistants, speech-to-text, music recommendation |
| **Text & Language** | Translation, chatbots, email auto-reply, text summarization |
| **Recommendation** | Movie suggestions, shopping suggestions, video feeds |
| **Finance & Security** | Fraud detection, credit risk checks |
| **Healthcare** | Detecting diseases from X-rays/scans, drug discovery |

---

## 2. Limitations of Traditional Machine Learning

Traditional ML (Linear/Logistic Regression, Decision Trees, Random Forests, KNN, SVM) is still widely used, but has key limits:

1. **Manual feature engineering:** Experts must hand-craft features, which is slow and may miss important patterns.
2. **Weak with unstructured data:** Struggles directly on raw pixels, audio waves, and text.
3. **Performance plateaus:** Accuracy stops improving beyond a certain data size, whereas deep learning keeps scaling.
4. **Difficulty with complex non-linear patterns:** Simple models struggle with speech or object recognition.
5. **Not end-to-end:** Multi-stage pipelines propagate errors from earlier steps; deep learning learns raw input $\rightarrow$ output directly.
6. **Poor at order and context:** Many traditional methods ignore sequence order (*"dog bites man"* vs. *"man bites dog"*).
7. **Little reuse of knowledge:** Deep networks can reuse learned features via **transfer learning**.

### Traditional ML vs. Deep Learning

| Aspect | Traditional ML | Deep Learning |
| :--- | :--- | :--- |
| **Feature creation** | Manual (by humans) | Automatic (learned) |
| **Best data type** | Structured (tables) | Unstructured (images, audio, text) |
| **Data needed** | Small to medium | Very large |
| **Hardware** | CPU is usually enough | GPU is often needed |
| **Training time** | Short (seconds to minutes) | Long (hours to days) |
| **Accuracy with more data** | Flattens out | Keeps improving |
| **Explainability** | Easier to explain | Often a "black box" |

> **Note:** For small tabular datasets, traditional ML (like Random Forest) is often faster, cheaper, and just as accurate.

---

## 3. Introduction to Neural Networks

### 3.1 Biological vs. Artificial Neuron

| Biological Neuron | Artificial Neuron |
| :--- | :--- |
| **Dendrites** (receive signals) | **Inputs ($x$)** |
| **Synapse** (connection strength) | **Weights ($w$)** |
| **Cell body** (combines signals) | **Weighted sum + bias, then activation function** |
| **Axon** (sends signal out) | **Output ($\hat{y}$)** |

### 3.2 Structure of a Neural Network

```mermaid
flowchart LR
    subgraph Input["Input Layer (3)"]
        X1((x1))
        X2((x2))
        X3((x3))
    end
    subgraph H1["Hidden Layer 1 (4)"]
        H11((h1))
        H12((h2))
        H13((h3))
        H14((h4))
    end
    subgraph H2["Hidden Layer 2 (4)"]
        H21((h5))
        H22((h6))
        H23((h7))
        H24((h8))
    end
    subgraph Output["Output Layer (2)"]
        Y1((y1))
        Y2((y2))
    end
    Input --> H1 --> H2 --> Output
```

* **Input layer:** Receives raw features (1 node per feature; passes data forward without calculation).
* **Hidden layer(s):** Perform transformations where learning happens. Many hidden layers = **deep neural network**.
* **Output layer:** Produces the final prediction (1 neuron for binary yes/no; $K$ neurons for $K$ classes).

### 3.3 Parameters of a Network

**Parameters** = all learnable **weights** and **biases**. For a `3 -> 4 -> 4 -> 2` network:

* **Weights:** $(3 \times 4) + (4 \times 4) + (4 \times 2) = 12 + 16 + 8 = 36$
* **Biases:** $4 + 4 + 2 = 10$ *(one per non-input neuron)*
* **Total parameters:** $36 + 10 = 46$

### 3.4 How Does a Network Learn? (Overview)

1. Initialize weights and biases with small random values.
2. **Forward propagation:** Pass inputs through the network to get a prediction.
3. **Compare:** Compute the error between prediction and target.
4. **Update:** Adjust weights and biases slightly to reduce the error.
5. Repeat steps 2–4 across the dataset until the error is small.

---

## 4. Building Blocks of a Neuron

### 4.1 Inputs ($x$)
Numerical feature values fed into the neuron (e.g., $x_1 =$ hours studied, $x_2 =$ attendance percentage).

### 4.2 Weights ($w$)
Control how important each input is:
* **Large positive weight:** Pushes output toward `1` ("yes").
* **Negative weight:** Pushes output toward `0` ("no").
* **Near zero:** Input is mostly ignored.
* **Why random initialization?** In multi-neuron layers, equal starting weights cause all neurons to learn the exact same thing; random values break symmetry.

### 4.3 Bias ($b$)
An extra learnable constant added to the weighted sum (not connected to any input) that shifts the decision boundary:
* **Positive bias:** Easier for the neuron to fire (`1`).
* **Negative bias:** Stricter threshold before firing.
* **Line analogy:** In $y = mx + c$, $w$ is the slope $m$ and $b$ is the intercept $c$. Without $b$, the line must pass through $(0, 0)$. Also, $\text{bias} = -\text{threshold}$.

### 4.4 Weighted Sum ($z$)

$$z = (w_1 \times x_1) + (w_2 \times x_2) + \dots + (w_n \times x_n) + b = \sum_{i=1}^{n} (w_i \times x_i) + b$$

**Example:** $x_1 = 2,\; x_2 = 3,\; w_1 = 0.5,\; w_2 = -0.2,\; b = 0.4$:
$$z = (0.5 \times 2) + (-0.2 \times 3) + 0.4 = 1.0 - 0.6 + 0.4 = 0.8$$

### 4.5 Activation Function $f(z)$

* **Why needed?** Without non-linear activations, stacking 100 layers still collapses into a single linear equation. Activation functions add **non-linearity** so networks can learn curves and complex boundaries.

| Name | Formula | Output Range | Typical Use |
| :--- | :--- | :--- | :--- |
| **Step** | $f(z) = 1 \text{ if } z \ge 0 \text{ else } 0$ | $\{0, 1\}$ | Original perceptron; binary threshold |
| **Sigmoid** | $f(z) = \frac{1}{1 + e^{-z}}$ | $(0, 1)$ | Binary classification output |
| **Tanh** | $f(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | Hidden layers (zero-centered) |
| **ReLU** | $f(z) = \max(0, z)$ | $[0, \infty)$ | Most common hidden-layer activation |
| **Softmax** | $\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0, 1)$, sums to $1$ | Multi-class output layer |

**Values at a glance:**

| $z$ | Step | Sigmoid | Tanh | ReLU |
| :---: | :---: | :---: | :---: | :---: |
| $-2$ | $0$ | $0.12$ | $-0.96$ | $0$ |
| $0$ | $1$ | $0.50$ | $0.00$ | $0$ |
| $2$ | $1$ | $0.88$ | $0.96$ | $2$ |

---

## 5. The Perceptron

### 5.1 What is a Perceptron?
Invented by Frank Rosenblatt in **1958**, the perceptron is a single artificial neuron using a **step activation function** for binary classification (`0` or `1`).

### 5.2 Equations & Steps
1. Compute weighted sum: $z = \sum (w_i \times x_i) + b$
2. Apply step function:
   $$\hat{y} = f(z) = \begin{cases} 1 & \text{if } z \ge 0 \\ 0 & \text{if } z < 0 \end{cases}$$

### 5.3 Worked Example: Should I Go to the Movie?
Inputs: $x_1 =$ good weather, $x_2 =$ friend free, $x_3 =$ enough money. Weights: $w_1 = 0.6, w_2 = 0.4, w_3 = 0.3, b = -0.7$.
* **Case A** $(1, 1, 0)$: $z = 0.6(1) + 0.4(1) + 0.3(0) - 0.7 = 0.3 \ge 0 \implies \hat{y} = 1$ *(Go)*
* **Case B** $(1, 0, 0)$: $z = 0.6(1) + 0.4(0) + 0.3(0) - 0.7 = -0.1 < 0 \implies \hat{y} = 0$ *(Do not go)*

### 5.4 Perceptron as an AND Gate
With $w_1 = 1,\; w_2 = 1,\; b = -1.5$:

| $x_1$ | $x_2$ | $z = x_1 + x_2 - 1.5$ | $\hat{y}$ | AND Target |
| :---: | :---: | :---: | :---: | :---: |
| $0$ | $0$ | $-1.5$ | $0$ | $0$ |
| $0$ | $1$ | $-0.5$ | $0$ | $0$ |
| $1$ | $0$ | $-0.5$ | $0$ | $0$ |
| $1$ | $1$ | $0.5$ | $1$ | $1$ |

### 5.5 Geometric View & Limitation
* $w_1 x_1 + w_2 x_2 + b = 0$ is a **straight line** (decision boundary).
* A single perceptron can only solve **linearly separable** problems (AND, OR). It **cannot solve XOR**, which motivated multi-layer networks with non-linear activations.

---

## 6. Forward Propagation

Forward propagation passes inputs in one direction—layer by layer from input to output—to produce a prediction $\hat{y}$:

$$a = f(W \cdot x + b)$$

### Example 1: Single Neuron with Sigmoid
Inputs $x_1 = 2, x_2 = 3$; weights $w_1 = 0.5, w_2 = 0.3$; bias $b = -1$:
$$z = (0.5 \times 2) + (0.3 \times 3) - 1 = 0.9$$
$$\hat{y} = \frac{1}{1 + e^{-0.9}} = \frac{1}{1 + 0.4066} \approx 0.71 \quad (\text{Class } 1 \text{ at } 0.5 \text{ cutoff})$$

### Example 2: Small Network (`2 -> 2 -> 1`)
Inputs: $x_1 = 1, x_2 = 0.5$. Hidden layer uses **ReLU**; output uses **Sigmoid**.

| Neuron | Weights | Bias |
| :--- | :--- | :---: |
| **Hidden $h_1$** | $0.4$ (from $x_1$), $0.6$ (from $x_2$) | $0.1$ |
| **Hidden $h_2$** | $-0.5$ (from $x_1$), $0.8$ (from $x_2$) | $0.2$ |
| **Output** | $0.9$ (from $h_1$), $0.5$ (from $h_2$) | $-0.2$ |

1. **Hidden layer:**
   * $z(h_1) = 0.4(1) + 0.6(0.5) + 0.1 = 0.8 \implies \text{ReLU}(0.8) = 0.8$
   * $z(h_2) = -0.5(1) + 0.8(0.5) + 0.2 = 0.1 \implies \text{ReLU}(0.1) = 0.1$
2. **Output layer:**
   * $z = 0.9(0.8) + 0.5(0.1) - 0.2 = 0.57 \implies \hat{y} = \text{sigmoid}(0.57) \approx 0.64$

---

## 7. Training Terms: Iteration, Epoch, Batch & Learning Rate

| Term | Meaning |
| :--- | :--- |
| **Iteration** | One parameter update (processing one batch) |
| **Epoch** | One complete pass through the entire training dataset |
| **Batch & Batch Size** | Number of samples processed before one weight update (`1` = online/perceptron, `N` = full batch, `32/64` = mini-batch) |

$$\text{Iterations per epoch} = \frac{\text{Number of training samples}}{\text{Batch size}}, \qquad \text{Total iterations} = \text{Iterations per epoch} \times \text{Epochs}$$

* **Example:** $1{,}000$ samples, batch size $100$, $20$ epochs $\implies 10$ iterations/epoch, $200$ total updates.

### Learning Rate ($\eta$ or $\alpha$)

Controls the step size of each update ($\text{change} = \eta \times \text{error} \times x_i$):

| Learning Rate | Behavior | Problem |
| :--- | :--- | :--- |
| **Too small** | Tiny steps | Very slow training |
| **Too large** | Overshoots optimal values | Unstable; may never converge |
| **Just right** | Steady decrease in error | Ideal convergence |

Training stops when there are no errors in a full epoch (for a perceptron), error is small enough, or max epochs are reached.

---

## 8. Perceptron Learning Rule

### 8.1 Formulas

$$\text{error} = y - \hat{y}$$
$$w_i^{\text{new}} = w_i^{\text{old}} + \eta \times \text{error} \times x_i$$
$$b^{\text{new}} = b^{\text{old}} + \eta \times \text{error}$$

| Target ($y$) | Predicted ($\hat{y}$) | Error | Effect on Weights & Bias |
| :---: | :---: | :---: | :--- |
| $1$ | $0$ | $+1$ | Weights (where $x_i \neq 0$) and bias increase ($z$ goes up) |
| $0$ | $1$ | $-1$ | Weights (where $x_i \neq 0$) and bias decrease ($z$ goes down) |
| Same | Same | $0$ | No update |

### 8.2 Complete Worked Example: Training AND Gate

Setup: $w_1 = 0.5, w_2 = 0.5, b = 0.2, \eta = 0.1$, batch size $= 1$ (4 iterations/epoch).

#### Epoch 1 (start: $w_1 = 0.5, w_2 = 0.5, b = 0.2$)
| $(x_1, x_2)$ | Target | $z$ Calculation | Pred | Error | $w_1$ | $w_2$ | $b$ |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| $(0, 0)$ | $0$ | $0.5(0) + 0.5(0) + 0.2 = 0.2$ | $1$ | $-1$ | $0.5$ | $0.5$ | $0.1$ |
| $(0, 1)$ | $0$ | $0.5(0) + 0.5(1) + 0.1 = 0.6$ | $1$ | $-1$ | $0.5$ | $0.4$ | $0.0$ |
| $(1, 0)$ | $0$ | $0.5(1) + 0.4(0) + 0.0 = 0.5$ | $1$ | $-1$ | $0.4$ | $0.4$ | $-0.1$ |
| $(1, 1)$ | $1$ | $0.4(1) + 0.4(1) - 0.1 = 0.7$ | $1$ | $0$ | $0.4$ | $0.4$ | $-0.1$ |

*End of Epoch 1: 3 errors.*

#### Epoch 2 (start: $w_1 = 0.4, w_2 = 0.4, b = -0.1$)
| $(x_1, x_2)$ | Target | $z$ Calculation | Pred | Error | $w_1$ | $w_2$ | $b$ |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| $(0, 0)$ | $0$ | $0.4(0) + 0.4(0) - 0.1 = -0.1$ | $0$ | $0$ | $0.4$ | $0.4$ | $-0.1$ |
| $(0, 1)$ | $0$ | $0.4(0) + 0.4(1) - 0.1 = 0.3$ | $1$ | $-1$ | $0.4$ | $0.3$ | $-0.2$ |
| $(1, 0)$ | $0$ | $0.4(1) + 0.3(0) - 0.2 = 0.2$ | $1$ | $-1$ | $0.3$ | $0.3$ | $-0.3$ |
| $(1, 1)$ | $1$ | $0.3(1) + 0.3(1) - 0.3 = 0.3$ | $1$ | $0$ | $0.3$ | $0.3$ | $-0.3$ |

*End of Epoch 2: 2 errors.*

#### Epoch 3 (start: $w_1 = 0.3, w_2 = 0.3, b = -0.3$)
| $(x_1, x_2)$ | Target | $z$ Calculation | Pred | Error | $w_1$ | $w_2$ | $b$ |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| $(0, 0)$ | $0$ | $0.3(0) + 0.3(0) - 0.3 = -0.3$ | $0$ | $0$ | $0.3$ | $0.3$ | $-0.3$ |
| $(0, 1)$ | $0$ | $0.3(0) + 0.3(1) - 0.3 = 0.0$ | $1$ | $-1$ | $0.3$ | $0.2$ | $-0.4$ |
| $(1, 0)$ | $0$ | $0.3(1) + 0.2(0) - 0.4 = -0.1$ | $0$ | $0$ | $0.3$ | $0.2$ | $-0.4$ |
| $(1, 1)$ | $1$ | $0.3(1) + 0.2(1) - 0.4 = 0.1$ | $1$ | $0$ | $0.3$ | $0.2$ | $-0.4$ |

*End of Epoch 3: 1 error ($z = 0.0$ outputs $1$ since $z \ge 0$).*

#### Epoch 4 (start: $w_1 = 0.3, w_2 = 0.2, b = -0.4$)
| $(x_1, x_2)$ | Target | $z$ Calculation | Pred | Error | $w_1$ | $w_2$ | $b$ |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| $(0, 0)$ | $0$ | $-0.4$ | $0$ | $0$ | $0.3$ | $0.2$ | $-0.4$ |
| $(0, 1)$ | $0$ | $-0.2$ | $0$ | $0$ | $0.3$ | $0.2$ | $-0.4$ |
| $(1, 0)$ | $0$ | $-0.1$ | $0$ | $0$ | $0.3$ | $0.2$ | $-0.4$ |
| $(1, 1)$ | $1$ | $0.1$ | $1$ | $0$ | $0.3$ | $0.2$ | $-0.4$ |

*End of Epoch 4: 0 errors — training stops!* Final rule: $\hat{y} = 1$ if $0.3x_1 + 0.2x_2 - 0.4 \ge 0$, else $0$.

### 8.3 Python Implementation

```python
import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])  # AND gate targets
w = np.array([0.5, 0.5])    # starting weights
b = 0.2                     # starting bias
lr = 0.1                    # learning rate

for epoch in range(1, 11):
    errors = 0
    for xi, target in zip(X, y):
        z = round(float(np.dot(w, xi) + b), 10)
        pred = 1 if z >= 0 else 0
        error = target - pred
        if error != 0:
            w = w + lr * error * xi
            b = b + lr * error
            errors += 1
    print(epoch, errors, w, b)
    if errors == 0:
        break
```

> **Perceptron Convergence Theorem:** Guaranteed to converge only on linearly separable data (AND, OR). Non-linearly separable data (XOR) requires multi-layer networks trained with backpropagation and gradient descent.

---

## 9. Quick Revision & Practice Questions

### Key Formulas
* **Weighted sum:** $z = \sum (w_i x_i) + b$
* **Sigmoid:** $f(z) = \frac{1}{1 + e^{-z}}$, **ReLU:** $f(z) = \max(0, z)$
* **Perceptron update:** $w_i^{\text{new}} = w_i^{\text{old}} + \eta (y - \hat{y}) x_i$, $\quad b^{\text{new}} = b^{\text{old}} + \eta (y - \hat{y})$

### Practice Questions
1. $w_1 = 0.5, w_2 = 0.5, b = -0.2$, input $(1, 0)$ with step activation $\rightarrow$ $z = 0.3 \implies \hat{y} = 1$.
2. $w_1 = 0.1, w_2 = 0.1, b = -0.5, \eta = 0.2$, input $(1, 1)$, target $y = 1$ $\rightarrow$ $z = -0.3 \implies \hat{y} = 0$, error $= +1 \implies w_1 = 0.3, w_2 = 0.3, b = -0.3$.
3. $600$ samples, batch size $100$ $\rightarrow$ $6$ iterations/epoch; $30$ iterations in $5$ epochs.
4. $\text{Sigmoid}(0) = 0.5$; $\text{ReLU}(-3) = 0$.
5. **Why activation functions?** Without them, stacked layers collapse into a single linear equation.
6. **Weight vs. Bias:** Weights scale inputs; bias shifts the activation threshold independently of inputs.
7. **Why can't a single perceptron solve XOR?** XOR is not linearly separable; no single straight line can separate its classes.

---

## Live Apps

* **ANN (Customer Churn Prediction):** [LiveApp](https://deeplearning-ggbky5kykzdeoqrnxtxar9.streamlit.app/)
* **RNN (IMDB Sentiment Analysis):** [LiveApp](https://deeplearning-u2mogmmvegtr5bnjsb6bso.streamlit.app/)
