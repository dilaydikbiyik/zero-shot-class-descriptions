# Margin-change bounds for cosine zero-shot classification (TODO A2)

This note formalises the informal argument in `experiments/run_synthetic.py`
and the paper's mechanism section: **why alignment change ($\Delta a$) governs
expected margin change, what exact prefactor multiplies it, and how neighbour
distances bound competitor spillover.**

Every inequality below is distribution-free (requires only unit vectors on
$\mathbb{S}^{D-1}$, no Gaussianity) and is verified numerically with zero
violations on all four synthetic worlds and all five real corpora by
`experiments/run_margin_bound.py` (`results/margin_bound.json`).

---

## Setup and notation

Let every document embedding $x = f(d) \in \mathbb{S}^{D-1}$ and every class
vector $v_c, v'_c \in \mathbb{S}^{D-1}$ be L2-normalised ($\|x\| = \|v_c\| =
\|v'_c\| = 1$). For class $c$ with document set $\mathcal{D}_c$:

- **Unnormalised class mean**:
  $$\bar{x}_c = \frac{1}{|\mathcal{D}_c|} \sum_{x \in \mathcal{D}_c} x = r_c \mu_c$$
  where $r_c = \|\bar{x}_c\| \in (0, 1]$ is the **class cohesion** (mean
  resultant length on the unit sphere; $r_c = 1$ iff all documents in class $c$
  are identical) and $\mu_c = \bar{x}_c / r_c \in \mathbb{S}^{D-1}$ is the
  **unit class centroid**.
- **Spherical dispersion (within-class scatter)**:
  $$\sigma_c^2 := \mathbb{E}_{x \sim c}[\|x - \bar{x}_c\|^2] = \mathbb{E}_{x \sim c}[\|x\|^2] - \|\bar{x}_c\|^2 = 1 - r_c^2, \qquad \sigma_c = \sqrt{1 - r_c^2}.$$
- **Class vector displacement and alignment change**:
  $$\delta_c := v'_c - v_c, \qquad a(v_c) := \langle v_c, \mu_c \rangle, \qquad \Delta a_c := a(v'_c) - a(v_c) = \langle \delta_c, \mu_c \rangle.$$
- **Pairwise centroid distance**: for any competitor class $j \ne c$,
  $$\rho_{cj} := \langle \mu_c, \mu_j \rangle = \cos\theta_{cj}, \qquad \theta_{cj} = \arccos(\rho_{cj}) \in [0, \pi].$$
- **Classification margin**:
  $$m(x; V) := \langle x, v_c \rangle - \max_{j \ne c} \langle x, v_j \rangle, \qquad \Delta m(x) := m(x; V') - m(x; V).$$

By linearity of the inner product, the expected change in own-class cosine
similarity for class $c$ is exact:

$$\mathbb{E}_{x \sim c}[\langle x, v'_c \rangle - \langle x, v_c \rangle] = \langle \bar{x}_c, \delta_c \rangle = r_c \Delta a_c.$$

---

## Theorem 1 — Exact single-class move

If only class $c$'s vector moves ($v_c \to v'_c$, while $v'_j = v_j$ for all
$j \ne c$), then:

1. **Own class (exact identity):**
   $$\mathbb{E}_{x \sim c}[\Delta m(x)] = r_c \Delta a_c.$$
2. **Spillover onto any competing class $k \ne c$:** the expected change in
   class $k$'s cosine similarity to class $c$ is
   $$\mathbb{E}_{x \sim k}[\langle x, v'_c \rangle - \langle x, v_c \rangle] = r_k \langle \mu_k, \delta_c \rangle = r_k \bigl(\Delta a_c \cos\theta_{kc} + \langle \mu_k^\perp, \delta_c^\perp \rangle\bigr),$$
   where $\delta_c = \Delta a_c \mu_c + \delta_c^\perp$ ($\delta_c^\perp \perp \mu_c$) and $\mu_k^\perp = \mu_k - \rho_{kc}\mu_c$ ($\|\mu_k^\perp\| = \sin\theta_{kc}$). By Cauchy–Schwarz,
   $$|\mathbb{E}_{x \sim k}[\langle x, \delta_c \rangle]| \le r_k \left( |\Delta a_c \cos\theta_{kc}| + \sin\theta_{kc}\sqrt{\|\delta_c\|^2 - \Delta a_c^2} \right).$$

*Proof.* For $x \in \mathcal{D}_c$, $\max_{j \ne c}\langle x, v'_j \rangle = \max_{j \ne c}\langle x, v_j \rangle$, so $\Delta m(x) = \langle x, \delta_c \rangle$ and taking the mean over $\mathcal{D}_c$ gives $r_c \Delta a_c$. For $x \in \mathcal{D}_k$, decomposing $\delta_c$ along and orthogonal to $\mu_c$ gives $\|\delta_c^\perp\|^2 = \|\delta_c\|^2 - \Delta a_c^2$, and $\langle \mu_k, \delta_c^\perp \rangle = \langle \mu_k^\perp, \delta_c^\perp \rangle$ satisfies $|\langle \mu_k^\perp, \delta_c^\perp \rangle| \le \|\mu_k^\perp\| \|\delta_c^\perp\| = \sin\theta_{kc}\sqrt{\|\delta_c\|^2 - \Delta a_c^2}$. $\square$

---

## Theorem 2 — Exact active-competitor sandwich for simultaneous rewrites

When all class vectors move simultaneously ($V \to V'$), let
$j^*(x) := \arg\max_{j \ne c} \langle x, v_j \rangle$ and
$j'^*(x) := \arg\max_{j \ne c} \langle x, v'_j \rangle$. Then for every class $c$:

$$r_c \Delta a_c - \mathbb{E}_{x \sim c}\bigl[\langle x, \delta_{j'^*(x)} \rangle\bigr] \;\le\; \mathbb{E}_{x \sim c}[\Delta m(x)] \;\le\; r_c \Delta a_c - \mathbb{E}_{x \sim c}\bigl[\langle x, \delta_{j^*(x)} \rangle\bigr].$$

*Proof.* By optimality of $j^*(x)$ and $j'^*(x)$:
$$\langle x, v'_{j'^*(x)} \rangle - \langle x, v_{j^*(x)} \rangle \le \langle x, v'_{j'^*(x)} \rangle - \langle x, v_{j'^*(x)} \rangle = \langle x, \delta_{j'^*(x)} \rangle,$$
and
$$\langle x, v'_{j'^*(x)} \rangle - \langle x, v_{j^*(x)} \rangle \ge \langle x, v'_{j^*(x)} \rangle - \langle x, v_{j^*(x)} \rangle = \langle x, \delta_{j^*(x)} \rangle.$$
Subtracting from $\langle x, \delta_c \rangle$ and taking the expectation over $x \sim c$ yields both inequalities. $\square$

---

## Theorem 3 — Distribution-free bound in terms of $\Delta a$ and neighbour distances

For every class $c$, writing $B_{cj} := |\Delta a_j \cos\theta_{cj}| + \sin\theta_{cj}\sqrt{\max(0, \|\delta_j\|^2 - \Delta a_j^2)}$ (and $B_{cj} := \|\delta_j\|$ if competitor $j$ has no centroid), the expected margin change satisfies:

$$r_c \Delta a_c - r_c \max_{j \ne c} \langle \mu_c, \delta_j \rangle - \sigma_c \max_{j \ne c} \|\delta_j\| \;\le\; \mathbb{E}_{x \sim c}[\Delta m(x)] \;\le\; r_c \Delta a_c - r_c \min_{j \ne c} \langle \mu_c, \delta_j \rangle + \sigma_c \max_{j \ne c} \|\delta_j\|,$$

and consequently the purely geometric neighbour-distance bound:

$$\bigl|\mathbb{E}_{x \sim c}[\Delta m(x)] - r_c \Delta a_c\bigr| \;\le\; r_c \max_{j \ne c} B_{cj} + \sigma_c \max_{j \ne c} \|\delta_j\|.$$

*Proof.* For any $x \in \mathcal{D}_c$, decompose $x = \bar{x}_c + (x - \bar{x}_c)$:
$$\langle x, \delta_{j'^*(x)} \rangle \le \max_{j \ne c} \langle x, \delta_j \rangle \le \max_{j \ne c} \bigl(r_c \langle \mu_c, \delta_j \rangle\bigr) + \|x - \bar{x}_c\| \max_{j \ne c} \|\delta_j\|.$$
Taking $\mathbb{E}_{x \sim c}[\cdot]$ and applying Jensen's inequality $\mathbb{E}_{x \sim c}[\|x - \bar{x}_c\|] \le \sqrt{\mathbb{E}_{x \sim c}[\|x - \bar{x}_c\|^2]} = \sigma_c$ gives the lower bound; applying the symmetric argument to $\langle x, \delta_{j^*(x)} \rangle \ge \min_{j \ne c} \langle x, \delta_j \rangle$ gives the upper bound. Finally, $|\langle \mu_c, \delta_j \rangle| \le B_{cj}$ by the orthogonal decomposition in Theorem 1. $\square$

---

## What the bound explains

1. **Why alignment change is the right quantity (and what scales it):** the
   leading signal is not bare $\Delta a_c$, but $r_c \Delta a_c$ — alignment
   change multiplied by class cohesion $r_c$.
2. **Where the account must hold:** when classes are compact ($r_c$ large,
   $\sigma_c$ small) and separated ($\cos\theta_{cj}$ small), competitor drag is
   small relative to $r_c \Delta a_c$, so margin gains track alignment gains.
3. **Where the account must weaken:** when classes overlap ($\cos\theta_{cj} \to 1$)
   or scatter ($\sigma_c \to 1$), a competitor moving toward its own centroid
   ($\Delta a_j > 0$) pulls class $c$'s documents by $r_c \cos\theta_{cj} \Delta a_j$,
   matching the failure regime observed in `run_synthetic.py`.
