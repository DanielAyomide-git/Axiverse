"""
Real NVP Flow — Weil-Petersson Distribution, h11 = 3   (v3 — fully stabilised)
================================================================================

═══════════════════════════════════════════════════════════════════════════
 HOW TO KNOW THE MODEL HAS LEARNED THE DISTRIBUTION
═══════════════════════════════════════════════════════════════════════════

 You are training to minimise reverse KL:  KL(q‖p) = E_q[log q(x) − log p(x)]
 The WP log_prob is unnormalised, so log p(x) = log p̃(x) − log Z.
 The loss converges to  −log Z + const,  which may be NEGATIVE.  That is fine.

 The correct convergence indicators (all printed during training) are:

   1.  diff_std  = std( log q(x) − log p̃(x) )  →  0
       This is the PRIMARY signal.  When q ∝ p, every sample has the same
       log q − log p up to the normalisation constant.  A shrinking std means
       the flow is learning the SHAPE of the target.

   2.  diff_mean = mean( log q(x) − log p̃(x) )  →  constant
       This constant equals −log Z (unknown normalisation).  It being stable
       (not drifting) means the flow is not degenerate.

   3.  Loss plateaus  (does NOT keep monotonically decreasing to −∞).
       A loss that never stops falling means the flow is finding a degenerate
       solution (e.g. concentrating mass somewhere that inflates log_p without
       paying the corresponding log_q cost).

   4.  log_q std  GROWS  to match log_p std.
       At initialisation log_q std ≈ 1 (nearly constant = coupling layers are
       identity).  As training progresses the scale networks activate and log_q
       starts to vary across samples.  When std(log_q) ≈ std(log_p) the flow
       has learned to discriminate high- and low-probability regions.

   5.  Corner plot shows CONCENTRATED structure, not flat or boundary-hugging.

 What you were seeing in v2 (wrong — now fixed):
   • KL ≈ −70 (large negative) — ActNorm scale parameters grew without bound,
     making log_q = log_q0 − Σ log_det → −∞ even though x was fine.
   • log_q std ≈ 1.2 throughout — all samples got the same log_q (no shape info).
   • Corner plot: mass concentrated at ±10 boundary — degenerate collapse.
   • OverflowError in tqdm — corner-plot pauses caused EMA overflow.

═══════════════════════════════════════════════════════════════════════════
 FIXES IN v3  (on top of v1/v2 fixes)
═══════════════════════════════════════════════════════════════════════════

### FIX v3-A  Remove ActNorm and LULinearPermute
  Both layers have UNCLAMPED trainable parameters that contribute to log_det.
  ActNorm.s (shape [1,d]) adds  sum(s)  to every sample's log_det equally —
  a free constant offset the optimiser exploits to drive the loss to −∞
  without learning the target shape.
  Fix: replace with Permute (fixed random permutation, log_det = 0 always).
  ALL log_det variation now comes solely from the tanh-clamped coupling layers.

### FIX v3-B  Prove log_det is globally bounded
  With ClampedMaskedAffineFlow (tanh scale) and Permute (zero log_det):
    max |log_det per coupling layer| = SCALE_MAX × n_unmasked_dims ≤ 2 × 2 = 4
    max |total log_det| = K × 4 = 16 × 4 = 64
  Divergence is impossible by construction.

### FIX v3-C  Fix tqdm OverflowError
  Generating corner plots (30–60 s) inside the tqdm loop causes the EMA
  accumulator to overflow after ~2900 iterations.
  Fix: heavy operations (corner plots, full validation) are done OUTSIDE
  the tqdm loop.  tqdm is paused (closed), the checkpoint runs, then a new
  tqdm bar picks up from the right position.  Lightweight logging (loss, KL)
  still happens inside via tqdm.write().

### FIX v3-D  Better diff_std convergence metric in compare_log_probs
  Added explicit diff_std tracking and a clear convergence verdict.

Previously fixed in v1/v2 (kept):
  v2-BUG1  q0.sample()  →  q0()  (get log_q0 from base sample)
  v2-BUG2  log_det never accumulated  (scale-network gradient was zero)
  v2-BUG3  log_q = log_q0, not log_q0 − Σ log_det
  v2-BUG4  generate_samples() ignored log_det  (delegate to nfm.sample())
  v2-BUG5  alpha → t via softplus → exp (sharper gradients)
  v2-BUG6  estimate_kl() validation utility
  v2-BUG7  compare_log_probs() validation utility
"""

import torch
import torch.nn as nn
import normflows as nf
from normflows.distributions.target import Target
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import corner
from tqdm import tqdm
import math

print(f"corner version: {corner.__version__}")

try:
    from cytools import Polytope
    CYTOOLS_AVAILABLE = True
except ImportError:
    CYTOOLS_AVAILABLE = False
    print("WARNING: cytools not installed — using MockCY placeholder.")

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

latent_size   = 3       # h11 = 3
K             = 16      # coupling layers
hidden_units  = 128
hidden_layers = 2
num_samples   = 256     # training batch size
max_iter      = 3000
show_iter     = 300     # lightweight logging frequency (inside tqdm)
plot_iter     = 600     # heavy checkpoint frequency (corner plot, OUTSIDE tqdm)
n_plot        = 10000
pdf_path      = "wp_flow_results.pdf"
learning_rate = 5e-4
weight_decay  = 1e-5
grad_clip     = 1.0

# ### FIX v3-B: SCALE_MAX bounds all log_det contributions
SCALE_MAX = 2.0         # per-dim bound on coupling log|det|

# ─────────────────────────────────────────────────────────────────────────────
# Calabi-Yau Geometry
# ─────────────────────────────────────────────────────────────────────────────
def setup_cy_geometry():
    points = [
        [ 0,  0,  0,  0], [-1, -2, -1, -1], [ 0,  0,  0,  1],
        [ 0,  0,  1,  0], [ 0,  1,  0,  0], [ 1,  0,  0,  0],
        [-1,  0,  0,  0], [ 0, -1,  0,  0]
    ]
    poly = Polytope(points)
    tri  = poly.triangulate()
    cy   = tri.get_cy()
    print(f"Calabi-Yau set up. h11 = {cy.h11()}")
    assert cy.h11() == latent_size
    return cy


class MockCY:
    """Stable analytic mock — Metric G_ij = 1/(ti·tj) + 2·δ_ij, Kappa = diag(√t)."""
    def h11(self): return 3

    def compute_kahler_metric(self, t):
        t = np.maximum(t, 1e-6)
        n = len(t)
        G = np.array([[1.0/(t[i]*t[j]) + (2.0 if i==j else 0.0)
                       for j in range(n)] for i in range(n)])
        return G

    def compute_kappa_matrix(self, t):
        return np.diag(np.sqrt(np.maximum(t, 1e-6)))


# ─────────────────────────────────────────────────────────────────────────────
# WP Target  (unnormalised)
# ─────────────────────────────────────────────────────────────────────────────
class WP(Target):
    """
    log p̃(α) = ½ log det( J(t)ᵀ G(t) J(t) )
    where t = exp(clip(α, −20, 20)) + ε  ∈  ℝ_{>0}^d.
    Normalisation constant Z is unknown — irrelevant for reverse-KL training.
    """
    def __init__(self, cy):
        super().__init__()
        self.cy = cy

    def log_prob(self, alpha):
        alpha_np   = alpha.detach().cpu().numpy()
        batch_size = alpha_np.shape[0]
        log_probs  = np.full(batch_size, -1e6)
        for i in range(batch_size):
            try:
                t             = self._alpha_to_t(alpha_np[i])
                km            = self.cy.compute_kahler_metric(t)
                jac           = self.cy.compute_kappa_matrix(t)
                metric        = jac @ (km @ jac)
                sign, log_det = np.linalg.slogdet(metric)
                if sign > 0:
                    log_probs[i] = 0.5 * log_det
            except Exception:
                pass
        return torch.tensor(log_probs, dtype=alpha.dtype, device=alpha.device)

    def _alpha_to_t(self, alpha):
        return np.exp(np.clip(alpha, -20.0, 20.0)) + 1e-6


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def run_diagnostics(target, n_test=200):
    print("\n--- Running log_prob diagnostics ---")
    test_alpha = torch.randn(n_test, latent_size)
    with torch.no_grad():
        lp = target.log_prob(test_alpha).numpy()
    finite_mask = lp > -1e5
    n_finite    = finite_mask.sum()
    print(f"  Finite log_probs : {n_finite}/{n_test} ({100*n_finite/n_test:.1f}%)")
    if n_finite > 0:
        print(f"  log_prob range   : [{lp[finite_mask].min():.3f}, {lp[finite_mask].max():.3f}]")
        print(f"  log_prob mean    : {lp[finite_mask].mean():.3f}")
    ok = n_finite >= n_test * 0.5
    print("  Status: OK" if ok else "  WARNING: >50% invalid")
    print("------------------------------------\n")
    return n_finite / n_test


# ─────────────────────────────────────────────────────────────────────────────
# Convergence Metrics
# ─────────────────────────────────────────────────────────────────────────────
def compute_convergence_metrics(nfm, n_samples=2000, label=""):
    """
    ### FIX v3-D: The PRIMARY convergence metric is diff_std.

    Returns a dict with:
      diff_std   : std( log q(x) − log p̃(x) ) — should DECREASE toward 0
      diff_mean  : mean(log q(x) − log p̃(x) ) — should converge to −log Z (constant)
      log_q_std  : should GROW to match log_p_std as training progresses
      log_p_std  : spread of target density over flow samples
      n_valid    : number of samples with finite log_p
    """
    nfm.eval()
    with torch.no_grad():
        x, log_q = nfm.sample(n_samples)
        log_p    = nfm.p.log_prob(x.to(device))
        valid    = log_p > -1e5
        n_valid  = int(valid.sum())
        if n_valid < 10:
            print(f"  [{label}] Too few valid samples ({n_valid}).")
            return {"diff_std": float('nan'), "diff_mean": float('nan'),
                    "n_valid": n_valid}
        lq   = log_q[valid].cpu().float().numpy()
        lp   = log_p[valid].cpu().float().numpy()
        diff = lq - lp

    m = {
        "diff_mean"  : float(np.mean(diff)),
        "diff_std"   : float(np.std(diff)),
        "log_q_mean" : float(np.mean(lq)),
        "log_q_std"  : float(np.std(lq)),
        "log_p_mean" : float(np.mean(lp)),
        "log_p_std"  : float(np.std(lp)),
        "n_valid"    : n_valid,
    }
    tag = f"[{label}] " if label else ""
    print(f"  {tag}diff_std={m['diff_std']:.4f}  diff_mean={m['diff_mean']:.4f}"
          f"  | log_q_std={m['log_q_std']:.3f}  log_p_std={m['log_p_std']:.3f}"
          f"  | n_valid={n_valid}")

    # Convergence verdict
    # diff_std < 1.0 and log_q_std > 0.5 * log_p_std means real learning
    if m['diff_std'] < 1.0 and m['log_q_std'] > 0.5 * m['log_p_std']:
        print(f"  ✓ CONVERGING: diff_std small, log_q tracking log_p")
    elif m['log_q_std'] < 0.5:
        print(f"  ✗ NOT YET LEARNING: log_q_std too small (coupling scales inactive)")
    elif m['diff_std'] > 20.0:
        print(f"  ✗ DIVERGED: diff_std too large (degenerate log_det offset)")
    else:
        print(f"  ~ TRAINING: diff_std still decreasing")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Initialise CY and Target
# ─────────────────────────────────────────────────────────────────────────────
cy     = setup_cy_geometry() if CYTOOLS_AVAILABLE else MockCY()
target = WP(cy)

health_frac = run_diagnostics(target)
if health_frac < 0.5:
    print("STOPPING: log_prob is broken for most inputs.")
    import sys; sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
# Base Distribution
# ─────────────────────────────────────────────────────────────────────────────
base = nf.distributions.base.DiagGaussian(latent_size)
with torch.no_grad():
    base.loc.fill_(0.0)
    base.log_scale.fill_(0.0)

# ─────────────────────────────────────────────────────────────────────────────
# ### FIX v3-A: ClampedMaskedAffineFlow  (tanh-bounded scale)
# ─────────────────────────────────────────────────────────────────────────────
class ClampedMaskedAffineFlow(nf.flows.MaskedAffineFlow):
    """
    RealNVP coupling layer with hard-bounded scale.

    scale = tanh(s_net(z_masked)) * SCALE_MAX
    ∴ log|det J| per layer ∈ [−SCALE_MAX·n_unmasked, +SCALE_MAX·n_unmasked]
    Divergence of log_det is impossible by construction.

    Both forward() and inverse() use the SAME scale formula so
    nfm.log_prob() (which calls inverse()) returns the correct density.
    """
    def __init__(self, b, t, s, scale_max=SCALE_MAX):
        super().__init__(b, t, s)
        self.scale_max = scale_max

    def forward(self, z):
        zm    = self.b * z
        scale = torch.tanh(self.s(zm)) * self.scale_max
        trans = self.t(zm)
        z_    = zm + (1 - self.b) * (z * torch.exp(scale) + trans)
        ld    = torch.sum((1 - self.b) * scale,
                          dim=list(range(1, self.b.dim())))
        return z_, ld

    def inverse(self, z):
        zm    = self.b * z
        scale = torch.tanh(self.s(zm)) * self.scale_max
        trans = self.t(zm)
        z_    = zm + (1 - self.b) * (z - trans) * torch.exp(-scale)
        ld    = -torch.sum((1 - self.b) * scale,
                           dim=list(range(1, self.b.dim())))
        return z_, ld


# ─────────────────────────────────────────────────────────────────────────────
# Build Flow
# ─────────────────────────────────────────────────────────────────────────────
def build_realnvp_flow(latent_size, K, hidden_units, hidden_layers, scale_max):
    """
    Stack: [ CouplingLayer → Permute ] × K

    ### FIX v3-A: NO ActNorm, NO LULinearPermute.
    Permute has log_det = 0 always (it is a permutation matrix, det = ±1).
    Therefore ALL log_det comes from coupling layers, which are tanh-bounded.

    Max |total log_det| = K × SCALE_MAX × max_unmasked_dims
                        = 16 × 2.0 × 2  =  64     (hard upper bound)
    """
    b     = torch.Tensor([1 if i % 2 == 0 else 0 for i in range(latent_size)])
    flows = []
    for i in range(K):
        s_net = nf.nets.MLP(
            [latent_size, *[hidden_units] * hidden_layers, latent_size],
            init_zeros=True
        )
        t_net = nf.nets.MLP(
            [latent_size, *[hidden_units] * hidden_layers, latent_size],
            init_zeros=True
        )
        mask = b if i % 2 == 0 else 1 - b
        flows.append(ClampedMaskedAffineFlow(mask, t_net, s_net, scale_max=scale_max))
        # Permute: fixed random permutation, log_det = 0
        flows.append(nf.flows.Permute(latent_size, mode='shuffle'))
    return flows


flows = build_realnvp_flow(latent_size, K, hidden_units, hidden_layers, SCALE_MAX)
nfm   = nf.NormalizingFlow(q0=base, flows=flows, p=target)
nfm.to(device)

n_params = sum(p.numel() for p in nfm.parameters())
print(f"Model parameters: {n_params:,}")
print(f"Flow stack: {K} × [CouplingLayer + Permute]  =  {2*K} layers total")
print(f"Max |total log_det|: {K} × {SCALE_MAX} × 2 = {K * SCALE_MAX * 2:.0f}  (hard bound)")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def generate_samples(nfm, n_samples=10000):
    """Draw samples via nfm.sample() which correctly tracks log_det."""
    nfm.eval()
    with torch.no_grad():
        x, _ = nfm.sample(n_samples)
    samples     = x.cpu().numpy()
    finite_rows = np.all(np.isfinite(samples), axis=1)
    return samples[finite_rows]


def make_corner_fig(nfm, n_samples=10000, title="Learned WP Distribution"):
    samples = generate_samples(nfm, n_samples=n_samples)
    if len(samples) < 100:
        print(f"  Only {len(samples)} finite samples — skipping corner plot.")
        return None
    labels = [r'$\alpha_1$', r'$\alpha_2$', r'$\alpha_3$']
    fig = corner.corner(
        samples, labels=labels,
        quantiles=[0.16, 0.5, 0.84], show_titles=True,
        title_fmt=".3f", title_kwargs={"fontsize": 11},
        plot_datapoints=False, plot_density=True,
        fill_contours=True, smooth=1.0, smooth1d=1.0,
        levels=(0.393, 0.675, 0.864), color='steelblue',
    )
    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


def make_loss_fig(loss_hist, diff_std_hist):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    ax1.plot(loss_hist, alpha=0.7, color='steelblue')
    ax1.set_xlabel('Iteration'); ax1.set_ylabel('Reverse KL Loss')
    ax1.set_title('Training Loss'); ax1.grid(True, alpha=0.3)

    if diff_std_hist:
        iters = [d['iter'] for d in diff_std_hist]
        stds  = [d['diff_std'] for d in diff_std_hist]
        ax2.plot(iters, stds, marker='o', color='darkorange')
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('std( log q − log p̃ )')
        ax2.set_title('PRIMARY convergence metric: diff_std → 0')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(0, color='k', linestyle='--', alpha=0.3, label='ideal')
        ax2.legend()

    plt.suptitle('Training Diagnostics — h11=3 WP Distribution', fontsize=13)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Training Loop
# ─────────────────────────────────────────────────────────────────────────────
def train_flow(nfm, max_iter, num_samples, learning_rate,
               weight_decay, grad_clip, show_iter, plot_iter, pdf):
    """
    Reverse-KL training:  min_θ E_{z~q0}[ log q_θ(f_θ(z)) − log p̃(f_θ(z)) ]

    ### FIX v3-C: heavy operations (corner plots, full validation) happen
    OUTSIDE the tqdm loop to prevent tqdm EMA overflow.
    Lightweight metrics (loss, diff_std) use tqdm.write() inside the loop.
    """
    optimizer = torch.optim.AdamW(
        nfm.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_iter
    )

    loss_hist     = []
    diff_std_hist = []  # tracks primary convergence metric
    nan_count     = 0
    it            = 0   # global iteration counter

    # ### FIX v3-C: split training into segments between plot checkpoints.
    # Each segment runs under its own tqdm bar; heavy work runs between segments.
    checkpoints = list(range(plot_iter, max_iter + 1, plot_iter))
    if max_iter not in checkpoints:
        checkpoints.append(max_iter)
    seg_start = 0

    for chk in checkpoints:
        seg_len = chk - seg_start
        # ── inner training segment ──────────────────────────────────────────
        pbar = tqdm(range(seg_len),
                    desc=f"Iter {seg_start}–{chk}",
                    total=seg_len, leave=True)
        for _ in pbar:
            it += 1
            nfm.train()
            optimizer.zero_grad()

            # FIXED (v1): q0() returns (z, log_q0)
            z, log_q = nfm.q0(num_samples)
            z     = z.to(device)
            log_q = log_q.to(device)

            nan_detected = False
            for flow in nfm.flows:
                z, log_det = flow(z)
                if torch.isnan(z).any() or torch.isnan(log_det).any():
                    nan_detected = True
                    nan_count   += 1
                    break
                # FIXED (v1): accumulate log_det
                log_q = log_q - log_det

            if nan_detected:
                continue

            x     = z
            log_p = nfm.p.log_prob(x)
            valid = log_p > -1e5
            if valid.sum() < 2:
                continue

            loss = (log_q[valid] - log_p[valid]).mean()
            loss = torch.nan_to_num(loss, nan=1e6, posinf=1e6, neginf=-1e6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nfm.parameters(), max_norm=grad_clip)
            optimizer.step()
            scheduler.step()
            loss_hist.append(loss.item())

            if it % show_iter == 0:
                lr = scheduler.get_last_lr()[0]
                tqdm.write(
                    f"  Iter {it}/{max_iter} | Loss: {loss.item():.4f} "
                    f"| LR: {lr:.2e} | NaNs: {nan_count}"
                )
        pbar.close()
        seg_start = chk

        # ── heavy checkpoint (OUTSIDE tqdm) ─────────────────────────────────
        print(f"\n── Checkpoint at iter {it} ──────────────────────────────")
        metrics = compute_convergence_metrics(nfm, n_samples=2000,
                                              label=f"iter {it}")
        if not math.isnan(metrics.get('diff_std', float('nan'))):
            diff_std_hist.append({'iter': it, 'diff_std': metrics['diff_std']})

        title = f"Learned WP Distribution (Iter {it})"
        fig   = make_corner_fig(nfm, n_samples=n_plot, title=title)
        if fig is not None:
            plt.show()
            pdf.savefig(fig)
            plt.close(fig)

    print(f"\nTotal NaN occurrences: {nan_count}")
    return loss_hist, diff_std_hist


# ─────────────────────────────────────────────────────────────────────────────
# Run Training
# ─────────────────────────────────────────────────────────────────────────────
print("\nStarting training...")
print(f"All plots will be saved to: {pdf_path}\n")

with PdfPages(pdf_path) as pdf:

    loss_hist, diff_std_hist = train_flow(
        nfm, max_iter, num_samples, learning_rate,
        weight_decay, grad_clip, show_iter, plot_iter,
        pdf=pdf
    )

    # ── Final convergence report ─────────────────────────────────────────────
    print("\n══════════════════════════════════════════")
    print("  FINAL CONVERGENCE REPORT")
    print("══════════════════════════════════════════")
    final_metrics = compute_convergence_metrics(nfm, n_samples=5000, label="FINAL")
    print()
    if diff_std_hist:
        first_std = diff_std_hist[0]['diff_std']
        last_std  = diff_std_hist[-1]['diff_std']
        if not (math.isnan(first_std) or math.isnan(last_std)):
            reduction = (1 - last_std / first_std) * 100 if first_std > 0 else 0
            print(f"  diff_std reduction: {first_std:.4f} → {last_std:.4f}"
                  f"  ({reduction:.1f}% reduction)")
            if reduction > 30:
                print("  ✓ Model HAS learned — significant diff_std reduction")
            else:
                print("  ~ Model learning slowly — consider more iterations")
    print("══════════════════════════════════════════\n")

    # ── Diagnostic plots ─────────────────────────────────────────────────────
    loss_fig = make_loss_fig(loss_hist, diff_std_hist)
    plt.show()
    pdf.savefig(loss_fig)
    plt.close(loss_fig)

    print("Generating final corner plot...")
    final_fig = make_corner_fig(nfm, n_samples=n_plot,
                                title="Final Learned WP Distribution — h11=3")
    if final_fig is not None:
        plt.show()
        pdf.savefig(final_fig)
        plt.close(final_fig)

    d_meta = pdf.infodict()
    d_meta['Title']   = 'WP Normalizing Flow Results — h11=3'
    d_meta['Author']  = 'RealNVP Training Script (v3)'
    d_meta['Subject'] = 'Weil-Petersson distribution, Calabi-Yau h11=3'

print(f"\nAll plots saved to: {pdf_path}")
print("Training complete!")
