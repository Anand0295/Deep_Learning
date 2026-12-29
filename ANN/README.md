# Artificial Neural Networks (ANN), Backpropagation & Chain Rule



## Part 1: Introduction to Neural Networks (ANN)

### 1.1 What is Deep Learning?
* **Deep Learning** is a branch of machine learning where computers learn from large amounts of data using layered artificial neurons—discovering patterns automatically instead of relying on hand-coded rules.
* **Traditional Programming:** Rules + Data $\rightarrow$ Output
* **Deep Learning:** Data + Outputs $\rightarrow$ Model learns the rules

### 1.2 Biological Neuron vs. Artificial Neuron

| Biological Neuron | Artificial Neuron |
| :--- | :--- |
| **Dendrites** (receive signals) | **Inputs ($x_1, x_2, \dots$)** |
| **Synapse** (connection strength) | **Weights ($w_1, w_2, \dots$)** (learnable) |
| **Cell body** (processes signals) | **Weighted sum + bias** ($z = \sum x_i w_i + b$) |
| **Fires or doesn't fire** | **Activation function** $f(z)$ |
| **Axon** (sends signal out) | **Output** ($\hat{y}$) |

### 1.3 Structure of an ANN

```mermaid
flowchart LR
    I["Input Layer (e.g., 784 pixels)"] --> H1["Hidden Layer 1 (edges)"]
    H1 --> H2["Hidden Layer 2 (shapes)"]
    H2 --> O["Output Layer (predictions)"]
```

* **Input Layer:** One node per feature (e.g., $28 \times 28 = 784$ pixels).
* **Hidden Layer(s):** Learn increasingly complex features; more layers = deeper network.
* **Output Layer:** Produces final predictions (1 node for binary; $K$ nodes for $K$ classes).

### 1.4 Weights and Bias

$$z = (x_1 \times w_1) + (x_2 \times w_2) + \dots + (x_n \times w_n) + b, \qquad \text{output} = f(z)$$

* **Weight ($w$):** Importance of an input (learned during training).
* **Bias ($b$):** Baseline shift added to $z$ independently of inputs.

### 1.5 Activation Functions & Non-Linearity

Without non-linear activations, stacking any number of layers collapses into a single linear equation.

| Activation | Formula | Output Range | Key Property / Use |
| :--- | :--- | :---: | :--- |
| **Sigmoid** | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | $(0, 1)$ | Binary classification output |
| **Tanh** | $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | Zero-centered; stronger gradients than Sigmoid |
| **ReLU** | $\max(0, z)$ | $[0, \infty)$ | Fast, reduces vanishing gradients; default for hidden layers |
| **Leaky ReLU** | $0.01z \text{ if } z < 0 \text{ else } z$ | $(-\infty, \infty)$ | Fixes "dying ReLU" by keeping negative slope |
| **Softmax** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ | $(0, 1)$, sums to $1$ | Multi-class output layer probabilities |

### Quick Keras Example

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

model = Sequential([
    Dense(4, activation="relu", input_shape=(3,)),
    Dense(1, activation="sigmoid"),
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=10)
```

---

## Part 2: Evolution of Neural Networks

### 2.1 Perceptron & Linear Separability
* **Perceptron (Rosenblatt, 1957):** Single neuron with a step function. Draws **one straight line** ($w_1 x_1 + w_2 x_2 + b = 0$), so it can only solve **linearly separable** tasks (AND, OR).
* **XOR Limitation (Minsky & Papert, 1969):** Inputs $(0,0), (1,1) \rightarrow 0$ and $(0,1), (1,0) \rightarrow 1$ sit diagonally opposite—no single line can separate them.

### 2.2 Multi-Layer Perceptron (MLP) & Feedforward Networks (FNN)
* Stacking hidden layers lets each neuron learn a boundary line and combine them into non-linear boundaries (e.g., solving XOR via `OR` + `NAND` combined by `AND`).
* **Forward Propagation:** Information flows one way (Input $\rightarrow$ Hidden $\rightarrow$ Output):
  $$Z_l = A_{l-1} W_l + b_l, \qquad A_l = f(Z_l)$$
* **Backpropagation (Intuition):** Measures prediction error via a loss function and sends error signals backward to update weights.

### 2.3 Loss Functions

| Loss Function | Formula | Used For |
| :--- | :--- | :--- |
| **Mean Squared Error (MSE)** | $\frac{1}{n}\sum (y - \hat{y})^2$ | Regression (penalizes large errors heavily) |
| **Binary Cross-Entropy** | $-[y \log(p) + (1 - y)\log(1 - p)]$ | Binary classification |
| **Categorical Cross-Entropy** | $-\sum y_i \log(p_i)$ | Multi-class classification |

---

## Part 3: Training Deep Neural Networks

### 3.1 Gradient Descent Variants

$$w_{\text{new}} = w_{\text{old}} - \eta \cdot \frac{\partial L}{\partial w}$$

| Variant | Gradient Computed From | Characteristics |
| :--- | :--- | :--- |
| **Batch GD** | Entire dataset | Smooth, accurate direction; slow on large data |
| **Stochastic GD (SGD)** | 1 sample per step | Fast, noisy zigzag path |
| **Mini-Batch GD** | Small batch (e.g., `32` or `64`) | Best balance; standard in practice |

### 3.2 Optimizers & Learning Rate

| Optimizer | How It Works | Best Use |
| :--- | :--- | :--- |
| **SGD** | Plain gradient step | Simple baselines |
| **RMSProp** | Divides LR by running average of recent squared gradients | RNNs, non-stationary/spiky loss landscapes |
| **Adam** | Combines **Momentum** + **RMSProp** (adaptive per-parameter LR) | Default choice for most deep learning tasks |

* **Learning Rate ($\eta$):** Typical starting values `0.01`, `0.001`, `0.0001`. Too high $\rightarrow$ overshoots/diverges; too low $\rightarrow$ very slow.

### 3.3 Underfitting, Overfitting & Regularization

| Problem | Symptoms | Remedies |
| :--- | :--- | :--- |
| **Underfitting** | High error on **both** train and test | More layers/neurons, train longer, reduce regularization |
| **Overfitting** | Low train error, **high** validation/test error | Dropout, L1/L2 regularization, Early Stopping, more data |

* **L1 Regularization (Lasso):** $\text{Loss} + \lambda \sum |w|$ *(drives small weights to zero; feature selection)*.
* **L2 Regularization (Ridge):** $\text{Loss} + \lambda \sum w^2$ *(shrinks weights smoothly; most common)*.
* **Dropout:** Randomly disables a fraction of neurons during training so the network cannot over-rely on any single neuron.
* **Early Stopping:** Stops training when validation loss stops improving / starts rising.
* **Batch Normalization:** Normalizes layer inputs to mean $0$, variance $1$—speeds up training and stabilizes learning.

---

## Part 4: Chain Rule & Backpropagation (Worked Math)

### 4.1 The Chain Rule in One Example

If $y$ depends on $u$ and $u$ depends on $x$, sensitivities multiply:
$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

* **Example:** $y = (3x + 1)^2$ at $x = 1$:
  * $u = 3(1) + 1 = 4$, $y = u^2 = 16$
  * $\frac{dy}{du} = 2u = 8$, $\frac{du}{dx} = 3 \implies \frac{dy}{dx} = 8 \times 3 = 24$
  * **Nudge check:** $x = 1.001 \implies u = 4.003 \implies y = 16.024009 \implies \frac{\Delta y}{\Delta x} = 24.009 \approx 24$

### 4.2 Backpropagation Through a 2-Hidden-Neuron Network (Sample S4)

Dependency chain:
$$L \leftarrow \hat{y} \leftarrow z_o \leftarrow \{v_1, v_2, b_o, h_1, h_2\} \leftarrow \{z_1, z_2\} \leftarrow \{w_{11}, w_{21}, b_1, w_{12}, w_{22}, b_2\}$$

Given S4 ($x_1 = 0.625, x_2 = 0.75, y = 1$) with $\hat{y} = 0.5372, h_1 = 0.6283, h_2 = 0.4471, v_1 = 0.3, v_2 = -0.2$:

#### Output Layer Local Derivatives & Gradients
| Link | Formula | Value for S4 |
| :--- | :--- | :--- |
| $\partial L / \partial \hat{y}$ | $\hat{y} - y$ | $0.5372 - 1 = -0.4628$ |
| $\partial \hat{y} / \partial z_o$ | $\hat{y}(1 - \hat{y})$ | $0.5372 \times 0.4628 = 0.2486$ |
| $\partial z_o / \partial v_1, \partial z_o / \partial v_2, \partial z_o / \partial b_o$ | $h_1, h_2, 1$ | $0.6283, 0.4471, 1$ |

$$\delta_o = \frac{\partial L}{\partial z_o} = (-0.4628)(0.2486) = -0.11506$$
$$\frac{\partial L}{\partial v_1} = \delta_o \cdot h_1 = -0.07229, \qquad \frac{\partial L}{\partial v_2} = \delta_o \cdot h_2 = -0.05144, \qquad \frac{\partial L}{\partial b_o} = \delta_o = -0.11506$$

#### Hidden Layer Gradients
$$\delta_1 = \delta_o \cdot v_1 \cdot h_1(1 - h_1) = (-0.11506)(0.3)(0.2335) = -0.00806$$
$$\delta_2 = \delta_o \cdot v_2 \cdot h_2(1 - h_2) = (-0.11506)(-0.2)(0.2472) = 0.00569$$

| Parameter | Gradient $\partial L / \partial \cdot$ | Sign |
| :--- | :---: | :--- |
| $w_{11}$ | $-0.00504$ | Negative |
| $w_{12}$ | $0.00356$ | Positive |
| $w_{21}$ | $-0.00605$ | Negative |
| $w_{22}$ | $0.00427$ | Positive |
| $b_1$ | $-0.00806$ | Negative |
| $b_2$ | $0.00569$ | Positive |
| $v_1$ | $-0.07229$ | Negative |
| $v_2$ | $-0.05144$ | Negative |
| $b_o$ | $-0.11506$ | Negative |

#### Gradient Check (Numerical Verification)
Nudging each parameter by $\pm \epsilon$ ($\epsilon = 10^{-6}$) and computing $\frac{L_+ - L_-}{2\epsilon}$ matches analytic backprop to ~8 decimal places (e.g., $w_{11}: -0.00503819$ analytic vs. $-0.00503819$ numerical).

#### General Form (Any Number of Layers)
* **Output layer:** $\delta^L = \frac{\partial L}{\partial a^L} \odot \sigma'(z^L)$
* **Hidden layer:** $\delta^l = (W^{l+1})^T \delta^{l+1} \odot \sigma'(z^l)$
* **Weights & biases:** $\frac{\partial L}{\partial W^l} = (a^{l-1})^T \delta^l, \quad \frac{\partial L}{\partial b^l} = \delta^l$

---

### 4.3 Gradient Deep Dive: Negative, Zero, and Positive

For $L(w) = (w - 3)^2$ with $\frac{dL}{dw} = 2(w - 3)$ and $\eta = 0.1$:

| Case | Start $w$ | Gradient | Update ($w - \eta g$) | New $w$ | Loss Before $\rightarrow$ After |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Negative** | $1$ | $-4$ | $1 - 0.1(-4)$ | $1.4$ | $4.00 \rightarrow 2.56$ |
| **Zero** | $3$ | $0$ | $3 - 0.1(0)$ | $3.0$ | $0.00 \rightarrow 0.00$ |
| **Positive** | $5$ | $+4$ | $5 - 0.1(4)$ | $4.6$ | $4.00 \rightarrow 2.56$ |

#### Five Reasons a Gradient Can Be Zero (or Near Zero)
1. **True minimum:** Loss is at the bottom of the bowl.
2. **Zero input:** $\frac{\partial L}{\partial w_{11}} = \delta_1 \cdot x_1 = 0$ whenever $x_1 = 0$.
3. **Saturated neuron (vanishing gradient):** For sigmoid, $\sigma'(z) \approx 0$ for large $|z|$ ($z=8 \implies \sigma' = 0.000335$).
4. **Dead ReLU:** $\text{ReLU}'(z) = 0$ for all $z < 0$.
5. **Cancellation / Plateau / Saddle point:** Opposite-sign sample gradients cancel when averaged across a batch.

> **Zero gradient $\neq$ solved:** Always verify convergence using validation loss, not gradient magnitude alone.

---

### 4.4 Updating Weights & Verifying Loss Reduction ($\eta = 0.5$)

| Parameter | Old Value | Gradient | $\eta \times \text{gradient}$ | New Value | Direction |
| :--- | :---: | :---: | :---: | :---: | :--- |
| $w_{11}$ | $0.2000$ | $-0.00504$ | $-0.00252$ | $0.20252$ | $\uparrow$ |
| $w_{12}$ | $-0.3000$ | $0.00356$ | $0.00178$ | $-0.30178$ | $\downarrow$ |
| $w_{21}$ | $0.4000$ | $-0.00605$ | $-0.00302$ | $0.40302$ | $\uparrow$ |
| $w_{22}$ | $0.1000$ | $0.00427$ | $0.00213$ | $0.09787$ | $\downarrow$ |
| $b_1$ | $0.1000$ | $-0.00806$ | $-0.00403$ | $0.10403$ | $\uparrow$ |
| $b_2$ | $-0.1000$ | $0.00569$ | $0.00284$ | $-0.10284$ | $\downarrow$ |
| $v_1$ | $0.3000$ | $-0.07229$ | $-0.03615$ | $0.33615$ | $\uparrow$ |
| $v_2$ | $-0.2000$ | $-0.05144$ | $-0.02572$ | $-0.17428$ | $\uparrow$ |
| $b_o$ | $0.0500$ | $-0.11506$ | $-0.05753$ | $0.10753$ | $\uparrow$ |

* **Forward pass after update (S4):** $\hat{y}$ moves from $0.5372 \rightarrow 0.5601$ (closer to $y = 1$).
* **Loss reduction (S4):** $L_{\text{before}} = \frac{1}{2}(1 - 0.5372)^2 = 0.1071 \rightarrow L_{\text{after}} = \frac{1}{2}(1 - 0.5601)^2 = 0.0967$ ($\Delta L = -0.0103$, a $9.7\%$ drop).
* **Calculus sanity check:** $\Delta L \approx -\eta \sum (\text{grad}^2) = -0.5 \times 0.02130 = -0.01065 \approx -0.01035$.

---

### 4.5 Full Training Loop & Convergence (5,000 Epochs)

```python
initialize weights and biases
for epoch in range(max_epochs):
    shuffle training data  # for SGD / mini-batch
    for batch in batches:
        preds = forward(batch)
        loss = compute_loss(preds, targets)
        grads = backprop(loss)  # chain rule
        update_weights(grads, lr)
    check validation_loss  # early stopping
```

* **Three learning phases (Batch GD, $\eta = 0.5$, 6 student samples):**
  1. **Plateau (Epochs 0–100):** Mean loss $0.12358 \rightarrow 0.11892$ (tiny opposing gradients).
  2. **Rapid descent (Epochs 100–1000):** Neurons specialize; loss drops to $0.00773$.
  3. **Slow refinement (Epochs 1000–5000):** Predictions approach $0$ and $1$; loss reaches $0.00054$ and all 6 samples classify correctly ($6/6$).

---

### 4.6 Hyperparameters & Multi-Class Softmax Summary

* **Vanishing/Exploding Gradients:** Repeated multiplication of small sigmoid derivatives ($\le 0.25$) shrinks early-layer gradients; large factors explode to `NaN`. Fixes: **ReLU**, **He/Xavier init**, **BatchNorm**, **Gradient Clipping**, **Residual connections**.
* **Multi-Class Softmax + Cross-Entropy Gradient:**
  For logits $[2.0, 1.0, 0.1]$ and true class $y = [1, 0, 0]$:
  $$p = [0.659, 0.242, 0.099], \qquad L = -\ln(0.659) = 0.417, \qquad \frac{\partial L}{\partial \text{logits}} = p - y = [-0.341, 0.242, 0.099]$$
* **Proper Evaluation:** Always split into **Train / Validation / Test**; tune on validation and touch the test set only once at the end.

---

## Live App

* [LiveApp](https://deeplearning-55zwn3ad2qxz7sbyq9cei8.streamlit.app/)
