# Technical Mathematical Foundations

## Model 1: TF-IDF (Term Frequency-Inverse Document Frequency)
TF-IDF calculates how relevant a word is to a document in a collection.

**Formulas**:
$$TF(t, d) = \frac{f_{t,d}}{\sum_{t' \in d}{f_{t',d}}}$$
Where $f_{t,d}$ is the raw count of term $t$ in document $d$. Sublinear TF uses $\log(1 + f_{t,d})$.

$$IDF(t, D) = \log\frac{N}{|\{d \in D : t \in d\}|}$$
Where $N$ is total documents.

**Cosine Similarity**:
$$cos(\theta) = \frac{A \cdot B}{||A|| ||B||} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2}\sqrt{\sum_{i=1}^{n} B_i^2}}$$
Used to determine vector directional similarity for overlapping words.

## Model 2: Transformer Attention Mechanism
Deep learning `all-MiniLM-L6-v2` leverages multi-head self-attention.

**Attention**:
$$Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$$
Query ($Q$), Key ($K$), and Value ($V$) identify contextual weights per word relative to neighbors. Context vectors of all words are pooled (mean pooling) and normalized to generate a single 384-dimensional representative embedding of the entire sentence block.

Cosine similarity here acts exactly the same as above but over continuous dense space rather than sparse keyword matrices. *(Reimers, N., & Gurevych, I. 2019)*

## Model 3: XGBoost (Extreme Gradient Boosting)
A scalable tree-boosting system pushing sequential improvements.

**Objective Function**:
$$Obj(\Theta) = L(\Theta) + \Omega(\Theta)$$
It sequentially adds trees optimizing training loss $L$ while penalizing complexity $\Omega$ (tree leaves and leaf weights).
Each new tree identifies the pseudo-residuals of the prior sequence's predictions to continuously refine the objective curve error rate until HIRE/MAYBE/REJECT classes converge confidently. *(Chen, T., & Guestrin, C. 2016)*
