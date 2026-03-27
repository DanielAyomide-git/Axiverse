"""
Real NVP (Non-Volume Preserving) Flow for Learning Complex Distributions
=========================================================================
3D Extension: Weil-Petersson Distribution for h11=3 Calabi-Yau

Changes in v7:
- All plots (intermediate corner plots + final loss curve + final corner)
  are saved to a single PDF: wp_flow_results.pdf
- Uses matplotlib.backends.backend_pdf.PdfPages — no extra dependencies
- Each checkpoint corner plot becomes one page; final plots appended at end
- PDF is written incrementally so partial results are saved even if
  training is interrupted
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

# CYTools imports
try:
    from cytools import Polytope

    CYTOOLS_AVAILABLE = True
except ImportError:
    CYTOOLS_AVAILABLE = False
    print("WARNING: cytools not installed — using stable MockCY placeholder.")

# ===========================
# Configuration
# ===========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

latent_size = 3  # h11 = 3
K = 32  # Number of flow layers
hidden_units = 128  # Wide coupling networks
hidden_layers = 3  # Deep coupling networks
num_samples = 128  # Training batch size
max_iter = 3000  # Training iterations
show_iter = 300  # Visualisation frequency
n_plot = 10000  # Samples for corner plots
pdf_path = "wp_flow_results.pdf"  # Output PDF filename

learning_rate = 1e-5
weight_decay = 1e-2
grad_clip = 0.5


# ===========================
# Calabi-Yau Geometry Setup
# ===========================
def setup_cy_geometry():
    points = [
        [0, 0, 0, 0],
        [-1, -2, -1, -1],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [-1, 0, 0, 0],
        [0, -1, 0, 0],
    ]
    poly = Polytope(points)
    tri = poly.triangulate()
    cy = tri.get_cy()
    print(f"Calabi-Yau set up. h11 = {cy.h11()}")
    assert cy.h11() == latent_size
    return cy


class MockCY:
    """
    Stable analytic MockCY for testing without cytools.
    Metric:  G_ij(t) = 1/(ti*tj) + 2*delta_ij  (always SPD)
    Kappa:   J_ij(t) = delta_ij * sqrt(ti)
    """

    def h11(self):
        return 3

    def compute_kahler_metric(self, t):
        t = np.maximum(t, 1e-6)
        n = len(t)
        G = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                G[i, j] = 1.0 / (t[i] * t[j])
                if i == j:
                    G[i, j] += 2.0
        return G

    def compute_kappa_matrix(self, t):
        t = np.maximum(t, 1e-6)
        return np.diag(np.sqrt(t))


# ===========================
# Custom WP Target Distribution
# ===========================
class WP(Target):
    """
    Weil-Petersson target distribution.
    log p(alpha) = 0.5 * log det( J^T G J )
    """

    def __init__(self, cy):
        super().__init__()
        self.cy = cy

    def log_prob(self, alpha):
        alpha_np = alpha.detach().cpu().numpy()
        batch_size = alpha_np.shape[0]
        log_probs = np.full(batch_size, -1e6)

        for i in range(batch_size):
            try:
                t = self._alpha_to_t(alpha_np[i])
                km = self.cy.compute_kahler_metric(t)
                jac = self.cy.compute_kappa_matrix(t)
                metric = jac @ (km @ jac)
                sign, log_det = np.linalg.slogdet(metric)
                if sign > 0:
                    log_probs[i] = 0.5 * log_det
            except Exception:
                pass

        return torch.tensor(log_probs, dtype=alpha.dtype, device=alpha.device)

    def _alpha_to_t(self, alpha):
        return np.log1p(np.exp(alpha)) + 1e-6


# ===========================
# Diagnostic
# ===========================
def run_diagnostics(target, n_test=200):
    print("\n--- Running log_prob diagnostics ---")
    test_alpha = torch.randn(n_test, latent_size)
    with torch.no_grad():
        lp = target.log_prob(test_alpha).numpy()

    finite_mask = lp > -1e5
    n_finite = finite_mask.sum()
    print(f"  Finite log_probs : {n_finite}/{n_test} ({100*n_finite/n_test:.1f}%)")
    if n_finite > 0:
        print(
            f"  log_prob range   : [{lp[finite_mask].min():.3f}, "
            f"{lp[finite_mask].max():.3f}]"
        )
        print(f"  log_prob mean    : {lp[finite_mask].mean():.3f}")
    if n_finite < n_test * 0.5:
        print("  WARNING: >50% of log_probs are -1e6.")
    else:
        print("  log_prob looks healthy — proceeding with training.")
    print("------------------------------------\n")
    return n_finite / n_test


# ===========================
# Initialise CY and Target
# ===========================
if CYTOOLS_AVAILABLE:
    cy = setup_cy_geometry()
else:
    cy = MockCY()

target = WP(cy)
health_frac = run_diagnostics(target)

if health_frac < 0.5:
    print("STOPPING: log_prob is broken for most inputs.")
    import sys

    sys.exit(1)

# ===========================
# Base Distribution
# ===========================
base = nf.distributions.base.DiagGaussian(latent_size)
with torch.no_grad():
    base.loc.fill_(0.0)
    base.log_scale.fill_(math.log(1.0))


# ===========================
# Real NVP Architecture
# ===========================
def build_realnvp_flow(latent_size, K, hidden_units, hidden_layers):
    b = torch.Tensor([1 if i % 2 == 0 else 0 for i in range(latent_size)])
    flows = []
    for i in range(K):
        s = nf.nets.MLP(
            [latent_size, *[hidden_units] * hidden_layers, latent_size], init_zeros=True
        )
        t_net = nf.nets.MLP(
            [latent_size, *[hidden_units] * hidden_layers, latent_size], init_zeros=True
        )
        mask = b if i % 2 == 0 else 1 - b
        flows.append(nf.flows.MaskedAffineFlow(mask, t_net, s))
    return flows


flows = build_realnvp_flow(latent_size, K, hidden_units, hidden_layers)

nfm = nf.NormalizingFlow(q0=base, flows=flows, p=target)
nfm.to(device)
print(f"Model parameters: {sum(p.numel() for p in nfm.parameters()):,}")


def generate_samples(nfm, n_samples=10000):
    """Generate samples and strip any rows containing NaN or Inf."""
    nfm.eval()
    with torch.no_grad():
        z = nfm.q0.sample(n_samples).float().to(device)
        x = z
        for flow in nfm.flows:
            x, _ = flow(x)
            x = torch.clamp(x, -5.0, 5.0)

    samples = x.cpu().numpy()
    finite_rows = np.all(np.isfinite(samples), axis=1)
    n_bad = (~finite_rows).sum()
    if n_bad > 0:
        print(f"  Removed {n_bad} non-finite sample rows before plotting.")
    return samples[finite_rows]


def make_corner_fig(nfm, n_samples=10000, title="Learned WP Distribution"):
    """
    Build and return a corner figure without displaying it.
    Returns None if too few finite samples are available.

    Caller is responsible for saving/showing the figure and closing it.
    """
    samples = generate_samples(nfm, n_samples=n_samples)

    if len(samples) < 100:
        print(f"  Only {len(samples)} finite samples — skipping corner plot.")
        return None

    labels = [r"$\alpha_1$", r"$\alpha_2$", r"$\alpha_3$"]

    fig = corner.corner(
        samples,
        labels=labels,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".3f",
        title_kwargs={"fontsize": 11},
        plot_datapoints=False,
        plot_density=True,
        fill_contours=True,
        smooth=1.0,
        smooth1d=1.0,
        levels=(0.393, 0.675, 0.864),
        color="steelblue",
    )

    fig.suptitle(title, fontsize=14, y=1.02)
    plt.tight_layout()
    return fig


# ===========================
# Loss Curve (returns figure)
# ===========================
def make_loss_fig(loss_hist):
    """Build and return the loss curve figure."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(loss_hist, alpha=0.7, color="steelblue")
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Reverse KL Loss", fontsize=12)
    ax.set_title("Training Loss Curve — h11=3 WP Distribution", fontsize=14)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# ===========================
# Training Loop
# ===========================
def train_flow(
    nfm, max_iter, num_samples, learning_rate, weight_decay, grad_clip, show_iter, pdf
):
    """
    Reverse KL training with NaN recovery.

    Each checkpoint corner plot is saved as a page in `pdf` immediately
    so results are preserved even if training is interrupted later.

    Args:
        pdf : open matplotlib PdfPages object
    """
    optimizer = torch.optim.AdamW(
        nfm.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_iter)

    loss_hist = []
    nan_count = 0
    consecutive_nans = 0

    for it in tqdm(range(max_iter)):
        nfm.train()
        optimizer.zero_grad()

        z = nfm.q0.sample(num_samples).float().to(device)
        x = z.clone()
        log_det_sum = torch.zeros(num_samples, device=device)
        nan_detected = False

        for flow in nfm.flows:
            x, log_det = flow(x)
            x = torch.clamp(x, -5.0, 5.0)
            log_det = torch.clamp(log_det, -100.0, 100.0)

            if torch.isnan(x).any() or torch.isnan(log_det).any():
                nan_detected = True
                nan_count += 1
                consecutive_nans += 1
                break

        if nan_detected:
            if nan_count <= 10:
                print(f"\nNaN at iteration {it} — skipping update.")
            if consecutive_nans > 50:
                print(
                    f"\nNaN streak of {consecutive_nans} — resetting optimizer state."
                )
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        if p.grad is not None:
                            p.grad.zero_()
                optimizer.state.clear()
                consecutive_nans = 0
            continue

        consecutive_nans = 0

        log_q = nfm.q0.log_prob(z) - log_det_sum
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

        if (it + 1) % show_iter == 0:
            lr = scheduler.get_last_lr()[0]
            valid_frac = valid.float().mean().item()
            print(
                f"\nIter {it+1}/{max_iter} | Loss: {loss.item():.4f} "
                f"| LR: {lr:.2e} | Valid log_p: {100*valid_frac:.1f}% "
                f"| Total NaNs: {nan_count}"
            )

            title = f"Learned WP Distribution (Iter {it+1})"
            fig = make_corner_fig(nfm, n_samples=n_plot, title=title)

            if fig is not None:
                plt.show()  # Display in notebook
                pdf.savefig(fig)  # Save page to PDF
                plt.close(fig)  # Free memory

    print(f"\nTotal NaN occurrences: {nan_count}")
    return loss_hist


# ===========================
# Run Training — PDF stays open for the full session
# ===========================
print("\nStarting training...")
print(f"All plots will be saved to: {pdf_path}\n")

with PdfPages(pdf_path) as pdf:

    # ---- Training (checkpoint plots saved inside) ----
    loss_hist = train_flow(
        nfm,
        max_iter,
        num_samples,
        learning_rate,
        weight_decay,
        grad_clip,
        show_iter,
        pdf=pdf,
    )

    # ---- Loss curve ----
    loss_fig = make_loss_fig(loss_hist)
    plt.show()
    pdf.savefig(loss_fig)
    plt.close(loss_fig)

    # ---- Final corner plot ----
    print("\nGenerating final corner plot...")
    final_fig = make_corner_fig(
        nfm, n_samples=n_plot, title="Final Learned WP Distribution — h11=3"
    )
    if final_fig is not None:
        plt.show()
        pdf.savefig(final_fig)
        plt.close(final_fig)

    # ---- PDF metadata ----
    d = pdf.infodict()
    d["Title"] = "WP Normalizing Flow Results — h11=3"
    d["Author"] = "RealNVP Training Script"
    d["Subject"] = "Weil-Petersson distribution, Calabi-Yau h11=3"

print(f"\nAll plots saved to: {pdf_path}")
print("Training complete!")
