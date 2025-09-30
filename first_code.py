

import os
import sys
import math
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold
from MKLpy.algorithms import EasyMKL
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics.pairwise import rbf_kernel as skl_rbf_kernel

# -----------------------------------------------------------------------------
# Global settings
# -----------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)
EPS = 1e-6

# -----------------------------------------------------------------------------
# 1. DATA LOADING
# -----------------------------------------------------------------------------
def load_data_102(features_file, labels_file, proto_file, NUM_SEEN):
    X_np    = np.loadtxt(features_file, dtype=np.float64)
    labs_np = np.loadtxt(labels_file,   dtype=np.int64)
    P_np    = np.loadtxt(proto_file,    dtype=np.float64)

    X      = F.normalize(torch.tensor(X_np, device=device), p=2, dim=1)
    labels = torch.tensor(labs_np, device=device)
    P      = F.normalize(torch.tensor(P_np, device=device), p=2, dim=1)

    # build per-sample attributes by indexing prototypes
    Y      = P[labels]  # shape (N, D_attr)
    return X, Y, labels

def load_prototypes_102(proto_file):
    P_np = np.loadtxt(proto_file, dtype=np.float64)
    P    = F.normalize(torch.tensor(P_np, device=device), p=2, dim=1)
    return P

def load_test_data_102(test_feat_file, test_label_file):
    X_np = np.loadtxt(test_feat_file, dtype=np.float64)
    labs = np.loadtxt(test_label_file, dtype=np.int64)
    X_test      = F.normalize(torch.tensor(X_np, device=device), p=2, dim=1)
    test_labels = torch.tensor(labs, device=device)
    return X_test, test_labels

# -----------------------------------------------------------------------------
# 2. CENTER LOSS (OPTIONAL)
# -----------------------------------------------------------------------------
class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim=102, lambda_center=1.0):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim, device=device))
        self.lambda_center = lambda_center

    def forward(self, features, labels):
        c_batch = self.centers[labels]
        dist = (features - c_batch).pow(2).sum(dim=1).mean()
        return self.lambda_center * dist

# -----------------------------------------------------------------------------
# 3. GMM EM for subspace
# -----------------------------------------------------------------------------
def gmm_em(X, n_components=3, steps=20):  #done
    N, d = X.shape
    idx = torch.randperm(N, device=device)[:n_components]
    means = X[idx].clone()
    covs  = [torch.eye(d, device=device)*0.5 for _ in range(n_components)]
    pis   = torch.ones(n_components, device=device)/n_components
    for _ in range(steps):
        resp = torch.zeros(N, n_components, device=device)
        for k in range(n_components):
            diff    = X - means[k]
            inv_cov = torch.linalg.inv(covs[k])
            det_cov = torch.linalg.det(covs[k])
            quad    = (diff @ inv_cov * diff).sum(dim=1)
            norm    = (2*math.pi)**(d/2) * torch.sqrt(torch.abs(det_cov)+1e-12)
            resp[:,k] = pis[k]*torch.exp(-0.5*quad)/(norm+1e-12)
        resp /= resp.sum(dim=1, keepdim=True)+1e-12
        Nk   = resp.sum(dim=0)
        pis  = Nk/(N+1e-12)
        for k in range(n_components):
            rk       = resp[:,k].unsqueeze(1)
            means[k] = (rk*X).sum(dim=0)/(Nk[k]+1e-12)
            diff     = X - means[k]
            wdiff    = diff.unsqueeze(2)*diff.unsqueeze(1)
            covs[k]  = (resp[:,k].view(-1,1,1)*wdiff).sum(dim=0)/(Nk[k]+1e-12) \
                       + 1e-6*torch.eye(d, device=device)
    return means, covs, pis

# -----------------------------------------------------------------------------
# 4. RBF and regression utilities
# -----------------------------------------------------------------------------
def rbf_kernel(X, Y, sigma):
    dist_sq = torch.cdist(X, Y)**2
    return torch.exp(-dist_sq/(2*sigma**2))

def compute_F_pred(w, X, sigma_list, reg_param, Y, normalize=True):
    K = sum(w[i]*rbf_kernel(X, X, s) for i,s in enumerate(sigma_list))
    n = K.shape[0]
    α = torch.linalg.solve(K + reg_param*torch.eye(n, device=device), Y)
    F_out = K @ α
    return F.normalize(F_out, p=2, dim=1) if normalize else F_out

def compute_alpha(w, X_ref, Y_ref, sigma_list, reg_param):
    K = sum(w[i]*rbf_kernel(X_ref, X_ref, s) for i,s in enumerate(sigma_list))
    n = K.shape[0]
    return torch.linalg.solve(K + reg_param*torch.eye(n, device=device), Y_ref)
    
def predict_F(w, X_query, X_ref, α, sigma_list, normalize=True):
    K_qr = sum(w[i]*rbf_kernel(X_query, X_ref, s) for i,s in enumerate(sigma_list))
    F_out = K_qr @ α
    #return torch.normalize(F_out, p=2, dim=1) if normalize else F_out
    return F.normalize(   F_out, p=2, dim=1) if normalize else F_out

# -----------------------------------------------------------------------------
# 5. Structured loss components
# -----------------------------------------------------------------------------
def get_subspace_basis(A, rank=3):
    U, S, Vt = torch.linalg.svd(A, full_matrices=False)
    return U[:, :min(rank, U.shape[1])]

def subspace_hinge(F_bin, Q_seen, Q_unseen, margin=0.2):
    # F_bin: (d,) feature vector
    # project onto seen and unseen subspaces
    # we treat Q_union = [Q_seen, Q_unseen]
    Q_union = torch.cat([Q_seen, Q_unseen], dim=1)  # (d, r_s+r_u)
    proj    = Q_union @ (Q_union.T @ F_bin)
    resid   = F_bin - proj
    # hinge: we want residual norm > margin for unseen, < margin for seen
    return torch.relu(margin - torch.norm(resid, dim=0))

def partwise_hinge_loss_1v3(
    F_bin, P_seen, P_unseen, labels,
    margin=0.3,
    num_parts=17,
    focus_parts=None,
):
    margin_t = torch.tensor(margin, device=device, dtype=torch.float64)
    B, D     = F_bin.shape
    part_dim = D // num_parts
    parts = focus_parts if focus_parts is not None else range(num_parts)

    total, count = 0.0, 0
    for i in range(B):
        lab = labels[i]
        if lab >= P_seen.size(0):
            continue
        f       = F_bin[i]
        pos_proto = P_seen[lab]
        loss_sum = 0.0
        for p in parts:
            start, end = p*part_dim, (p+1)*part_dim
            f_part     = f[start:end]
            pos_part   = pos_proto[start:end]
            sim_pos    = F.cosine_similarity(f_part.unsqueeze(0), pos_part.unsqueeze(0), dim=1)[0]
            negs       = P_unseen[:, start:end]
            sims_neg   = F.cosine_similarity(
                f_part.unsqueeze(0).expand(negs.size(0), -1),
                negs, dim=1
            )
            top3       = torch.topk(sims_neg, 3, largest=True).values
            loss_sum  += torch.relu(margin_t + top3 - sim_pos).mean()
        total += loss_sum / len(parts)
        count += 1
    return (total/count) if count>0 else torch.tensor(0.0, device=device)

def lda_hinge_loss_seen_only(F_bin, P_seen, P_unseen, labels, margin_lda, bias_lda):
    m_s   = P_seen.mean(dim=0)
    m_u   = P_unseen.mean(dim=0)
    w_lda = F.normalize(m_s - m_u, p=2, dim=0)
    proj  = F_bin @ w_lda + bias_lda
    seen_mask = (labels < P_seen.size(0))
    if seen_mask.any():
        return torch.relu(margin_lda - proj[seen_mask]).mean()
    else:
        return torch.tensor(0.0, device=proj.device)

# -----------------------------------------------------------------------------
# 6. Learnable weights for losses
# -----------------------------------------------------------------------------
class LossParams(nn.Module):
    def __init__(self, class_loss_weight=0.5, triplet_weight=1.0, center_loss_weight=0.0):
        super().__init__()
        self.class_loss_weight  = nn.Parameter(torch.tensor(class_loss_weight,  device=device))
        self.triplet_weight     = nn.Parameter(torch.tensor(triplet_weight,     device=device))
        self.center_loss_weight = nn.Parameter(torch.tensor(center_loss_weight, device=device))

class NonSmoothParams(nn.Module):
    def __init__(self, alpha_init=1.0, gamma_init=1.0, lambda_init=1.0, omega_init=1.0, lda_bias_init=0.0):
        super().__init__()
        self.alpha_subspace = nn.Parameter(torch.tensor(alpha_init,  device=device))
        self.gamma_partwise = nn.Parameter(torch.tensor(gamma_init,  device=device))
        self.lambda_lda     = nn.Parameter(torch.tensor(lambda_init, device=device))
        self.omega_anchor   = nn.Parameter(torch.tensor(omega_init, device=device))
        self.lda_bias       = nn.Parameter(torch.tensor(lda_bias_init, device=device))

# -----------------------------------------------------------------------------
# 7. Smooth multi-class loss
# -----------------------------------------------------------------------------
def smooth_loss_cls(w_cls, X_train, Y_train, sigma_list, reg_param,
                    labels, P_seen, triplet_margin, loss_params, center_loss_module):
    F_pred = compute_F_pred(w_cls, X_train, sigma_list, reg_param, Y_train)
    B, _ = F_pred.shape
    cos_losses = []
    for i in range(B):
        lab = labels[i].item()
        if lab < P_seen.size(0):
            proto = P_seen[lab]
            sim   = F.cosine_similarity(F_pred[i].unsqueeze(0), proto.unsqueeze(0))[0]
            cos_losses.append(1.0 - sim)
    cos_loss = torch.stack(cos_losses).mean() if cos_losses else torch.tensor(0.0, device=device)
    # batch-hard triplet
    dist = torch.cdist(F_pred, F_pred, p=2)
    pos_mask = labels.unsqueeze(1)==labels.unsqueeze(0)
    hardest_pos = (dist*pos_mask).max(dim=1).values
    neg_mask = ~pos_mask
    hardest_neg = (dist + 1e6*pos_mask).min(dim=1).values
    trip_loss = torch.relu(hardest_pos - hardest_neg + triplet_margin).mean()
    c_loss    = center_loss_module(F_pred, labels) if center_loss_module else torch.tensor(0.0, device=device)
    total = (loss_params.class_loss_weight * cos_loss
             + loss_params.triplet_weight * trip_loss
             + loss_params.center_loss_weight * c_loss)
    return total, F_pred

def update_w_cls(w_cls_init, X_train, Y_train, labels, P_seen,
                 sigma_list, reg_param, triplet_margin,
                 loss_params, center_loss_module,
                 steps=5, lr=1e-2):
    w_cls = w_cls_init.clone().detach().requires_grad_(True)
    opt   = torch.optim.Adam([w_cls] + list(loss_params.parameters()), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss, _ = smooth_loss_cls(
            w_cls, X_train, Y_train, sigma_list,
            reg_param, labels, P_seen,
            triplet_margin, loss_params, center_loss_module
        )
        loss.backward()
        opt.step()
        with torch.no_grad():
            # ensure non-negativity & simplex
            w_cls.clamp_(min=EPS)
            w_cls /= (w_cls.sum()+EPS)
            # clamp loss weights
            loss_params.class_loss_weight.clamp_(min=EPS)
            loss_params.triplet_weight.clamp_(min=EPS)
            loss_params.center_loss_weight.clamp_(min=EPS)
    return w_cls.detach()

# -----------------------------------------------------------------------------
# 8. Binary MKL subproblem with proximal projections & anchor hinge
# -----------------------------------------------------------------------------
def update_w_bin_subspace_partwise(
        w_bin_init, z_bin, u_bin,
        X_train, Y_train,
        sigma_list, reg_param,
        Q_seen, Q_unseen, P_seen, P_unseen,
        anchors, anchor_margins,
        labels, subspace_margin, partwise_margin, lda_margin,
        non_smooth_params,
        rho,
        steps=5, lr=1e-2
    ):
    w_bin = w_bin_init.clone().detach().requires_grad_(True)
    opt   = torch.optim.Adam([w_bin] + list(non_smooth_params.parameters()), lr=lr)
    target = (z_bin - u_bin).detach()

    for _ in range(steps):
        opt.zero_grad()
        # ADMM quadratic penalty
        penalty = 0.5 * rho * ((w_bin - target)**2).sum()

        # compute binary RKHS embedding
        F_bin = compute_F_pred(w_bin, X_train, sigma_list, reg_param, Y_train, normalize=False)
        B, _  = F_bin.shape

        # 1) subspace hinge loss
        sub_l = torch.tensor(0.0, device=device)
        for i in range(B):
            sub_l += subspace_hinge(F_bin[i], Q_seen, Q_unseen, subspace_margin)
        sub_l = sub_l / B

        # 2) partwise hinge loss
        part_l = partwise_hinge_loss_1v3(
            F_bin, P_seen, P_unseen, labels,
            margin=partwise_margin
        )

        # 3) LDA hinge loss
        lda_l = lda_hinge_loss_seen_only(F_bin, P_seen, P_unseen, labels, lda_margin, non_smooth_params.lda_bias)

        # 4) Anchor hinge loss
        anchor_l = torch.tensor(0.0, device=device)
        for i in range(B):
            dists = torch.norm(anchors - F_bin[i].unsqueeze(0), dim=1)
            losses = F.relu(anchor_margins - dists)
            anchor_l += losses.mean()
        anchor_l = anchor_l / B

        # total loss
        total_loss = (
            penalty
            + non_smooth_params.alpha_subspace * sub_l
            + non_smooth_params.gamma_partwise * part_l
            + non_smooth_params.lambda_lda * lda_l
            + non_smooth_params.omega_anchor * anchor_l
        )

        total_loss.backward()
        opt.step()
        with torch.no_grad():
            # clamp non-smooth weights
            non_smooth_params.alpha_subspace.clamp_(min=EPS)
            non_smooth_params.gamma_partwise.clamp_(min=EPS)
            non_smooth_params.lambda_lda.clamp_(min=EPS)
            non_smooth_params.omega_anchor.clamp_(min=EPS)
            # project w_bin onto simplex
            w_bin.clamp_(min=0)
            w_bin /= (w_bin.sum()+EPS)

    return w_bin.detach(), non_smooth_params

# -----------------------------------------------------------------------------
# 9. Full ADMM training with adaptive rho
# -----------------------------------------------------------------------------
def train_ADMM_GMMSubspace_AlphaGamma(
        train_feat, train_labels, proto_file,
        sigma_list, reg_param,
        max_iter, warmup_iters,
        triplet_margin, loss_params_init, center_loss_module,
        subspace_margin, partwise_margin,
        alpha_init, gamma_init, lambda_init, omega_init, lda_margin,
        rho_init,
        steps_cls, steps_bin, lr_cls, lr_bin,
        n_components, subspace_rank, gmm_steps, n_anchors, NUM_SEEN
    ):
    # load data & prototypes
    X_train, Y_train, labels = load_data_102(train_feat, train_labels, proto_file, NUM_SEEN)
    P_all    = load_prototypes_102(proto_file)
    P_seen   = P_all[:NUM_SEEN]
    P_unseen = P_all[NUM_SEEN:]

    # compute subspace bases
    means_s,_,_ = gmm_em(P_seen,   n_components, gmm_steps)
    Q_seen      = get_subspace_basis(means_s.T,  rank=subspace_rank)
    means_u,_,_ = gmm_em(P_unseen, n_components, gmm_steps)
    Q_unseen    = get_subspace_basis(means_u.T, rank=subspace_rank)

    # form anchors + margins
    km   = KMeans(n_clusters=n_anchors, random_state=42)
    A_np = km.fit(P_seen.cpu().numpy()).cluster_centers_
    anchors          = torch.tensor(A_np, device=device)
    anchor_margins   = []
    for a in anchors:
        d_u = torch.norm(a.unsqueeze(0)-P_unseen, dim=1).min()
        d_s = torch.norm(a.unsqueeze(0)-P_seen,   dim=1).min()
        anchor_margins.append(d_u - d_s)
    anchor_margins = torch.stack(anchor_margins)

    # init variables
    M            = len(sigma_list)
    w_cls        = torch.ones(M, device=device)/M
    w_bin        = torch.ones(M, device=device)/M
    z_bin        = w_bin.clone()
    u_bin        = torch.zeros_like(w_bin)
    non_smooth   = NonSmoothParams(alpha_init, gamma_init, lambda_init, omega_init).to(device)
    loss_params  = LossParams(**loss_params_init).to(device)

    rho      = rho_init
    prev_obj = float('inf')
    best_obj = float('inf')
    best     = {}

    # ADMM loop
    for k in range(max_iter):
        # 1) smooth update
        w_cls = update_w_cls(
            w_cls, X_train, Y_train, labels, P_seen,
            sigma_list, reg_param, triplet_margin,
            loss_params, center_loss_module,
            steps=steps_cls, lr=lr_cls
        )
        loss_c, _ = smooth_loss_cls(
            w_cls, X_train, Y_train, sigma_list,
            reg_param, labels, P_seen,
            triplet_margin, loss_params, center_loss_module
        )

        if k < warmup_iters:
            print(f"[WARMUP] Iter {k+1}/{max_iter}, cls_loss={loss_c.item():.4f}")
        else:
            print(f"[JOINT]  Iter {k+1}/{max_iter}, cls_loss={loss_c.item():.4f}, "
                  f"α={non_smooth.alpha_subspace.item():.4f}, "
                  f"γ={non_smooth.gamma_partwise.item():.4f}, "
                  f"λ_lda={non_smooth.lambda_lda.item():.4f}, "
                  f"ω={non_smooth.omega_anchor.item():.4f}")
            # 2) binary subproblem
            w_bin, non_smooth = update_w_bin_subspace_partwise(
                w_bin, z_bin, u_bin,
                X_train, Y_train,
                sigma_list, reg_param,
                Q_seen, Q_unseen, P_seen, P_unseen,
                anchors, anchor_margins,
                labels, subspace_margin, partwise_margin, lda_margin,
                non_smooth, rho,
                steps=steps_bin, lr=lr_bin
            )
            # 3) consensus & dual update
            z_old = z_bin.clone()
            z_bin = w_bin + u_bin
            u_bin = u_bin + (w_bin - z_bin)

        # evaluate objective
        F_bin = compute_F_pred(w_bin, X_train, sigma_list, reg_param, Y_train)
        sub_l = torch.tensor(0.0, device=device)
        for i in range(F_bin.size(0)):
            sub_l += subspace_hinge(F_bin[i], Q_seen, Q_unseen, subspace_margin)
        sub_l /= F_bin.size(0)
        part_l = partwise_hinge_loss_1v3(F_bin, P_seen, P_unseen, labels, margin=partwise_margin)
        lda_l  = lda_hinge_loss_seen_only(F_bin, P_seen, P_unseen, labels, lda_margin, non_smooth.lda_bias)
        anchor_l = torch.tensor(0.0, device=device)
        for i in range(F_bin.size(0)):
            dists = torch.norm(anchors - F_bin[i].unsqueeze(0), dim=1)
            anchor_l += F.relu(anchor_margins - dists).mean()
        anchor_l /= F_bin.size(0)

        overall_obj = (loss_c.item()
                       + non_smooth.alpha_subspace.item()*sub_l.item()
                       + non_smooth.gamma_partwise.item()*part_l.item()
                       + non_smooth.lambda_lda.item()*lda_l.item()
                       + non_smooth.omega_anchor.item()*anchor_l.item())
        print(f"[EVAL]   Iter {k+1}/{max_iter}, obj={overall_obj:.4f}")

        # adaptive rho
        if overall_obj > prev_obj:
            rho *= 1.05
        else:
            rho *= 0.95
        prev_obj = overall_obj

        # track best
        if overall_obj < best_obj:
            best_obj = overall_obj
            best = {
                "w_cls": w_cls.clone(),
                "w_bin": w_bin.clone(),
                "alpha": non_smooth.alpha_subspace.clone(),
                "gamma": non_smooth.gamma_partwise.clone(),
                "lambda": non_smooth.lambda_lda.clone(),
                "omega": non_smooth.omega_anchor.clone(),
                "lda_bias": non_smooth.lda_bias.clone(),
                "class_w": loss_params.class_loss_weight.clone(),
                "triplet_w": loss_params.triplet_weight.clone(),
                "center_w": loss_params.center_loss_weight.clone()
            }

    print(f"Training done. best_obj={best_obj:.4f}")
    #return best
    return best, anchor_margins, anchors

# -----------------------------------------------------------------------------
# 10. Inference, baselines, and main()
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# 10. Binary decision (unchanged)
# -----------------------------------------------------------------------------
def binary_decision_old(F_bin, P_seen, P_unseen, Q_seen, Q_unseen,
                    alpha, gamma, lda_lambda, lda_bias,
                    subspace_margin, partwise_margin, lda_margin,
                    margin_boundary):
    """
    F_bin:    (B, D) binary embeddings
    P_seen, P_unseen: prototype tensors
    Q_seen, Q_unseen: subspace bases
    alpha, gamma, lda_lambda: learned weights
    lda_bias: learned shift on the LDA projection
    ... margins & boundary as before ...
    """
    B, _ = F_bin.shape
    decisions = torch.zeros(B, dtype=torch.bool, device=F_bin.device)

    # precompute the global LDA direction
    m_s   = P_seen.mean(dim=0)
    m_u   = P_unseen.mean(dim=0)
    w_lda = F.normalize(m_s - m_u, p=2, dim=0)

    for i in range(B):
        f = F_bin[i]

        # 1) subspace‐hinge term
        U,_,_ = torch.linalg.svd(f.unsqueeze(1), full_matrices=False)
        sub_v = subspace_hinge(U, Q_seen, Q_unseen, margin=subspace_margin)

        # 2) partwise‐hinge term
        # we reconstruct a pseudo‐label for partwise loss
        sims   = F.cosine_similarity(f.unsqueeze(0), P_seen, dim=1)
        pseudo = sims.argmax()
        part_v = partwise_hinge_loss_1v3(f.unsqueeze(0),
                                         P_seen, P_unseen,
                                         torch.tensor([pseudo], device=f.device),
                                         margin=partwise_margin)

        # 3) LDA‐hinge term with bias
        proj   = (f @ w_lda) + lda_bias
        mask_seen = (pseudo < P_seen.size(0))  # same check, or use labels[i]
        # hinge: seen → proj should exceed +lda_margin; unseen → proj < -lda_margin
        loss_s = F.relu(lda_margin - proj)    if mask_seen else torch.tensor(0., device=f.device)
        loss_u = F.relu(lda_margin + proj)    if not mask_seen else torch.tensor(0., device=f.device)
        #lda_v  =  # LDA‐hinge for single sample (with bias)
        lda_v = lda_hinge_loss_seen_only(f.unsqueeze(0), P_seen, P_unseen, pseudo.unsqueeze(0), lda_margin,lda_bias)

        # 4) final weighted score
        score = alpha * sub_v + gamma * part_v + lda_lambda * lda_v

        # 5) decide: if combined score < boundary, mark as “seen”
        decisions[i] = (score < margin_boundary)

    return decisions
def binary_decision(F_bin, P_seen, P_unseen, Q_seen, Q_unseen,
                    alpha, gamma, lda_lambda, lda_bias, omega,
                    subspace_margin, partwise_margin, lda_margin,
                    anchor_margins, anchors,
                    margin_boundary):
    """
    F_bin:          (B, D) binary embeddings
    P_seen, P_unseen: prototype tensors
    Q_seen, Q_unseen: subspace bases
    alpha, gamma, lda_lambda, omega: weights for terms
    lda_bias:       scalar bias term in LDA direction
    anchor_margins: (A,) margin values for each anchor
    anchors:        (A, D) anchor vectors
    margin_boundary: scalar decision threshold
    """
    B, _ = F_bin.shape
    decisions = torch.zeros(B, dtype=torch.bool, device=F_bin.device)

    # Global LDA direction
    m_s = P_seen.mean(dim=0)
    m_u = P_unseen.mean(dim=0)
    w_lda = F.normalize(m_s - m_u, p=2, dim=0)

    for i in range(B):
        f = F_bin[i]

        # (1) Subspace-hinge score
        U, _, _ = torch.linalg.svd(f.unsqueeze(1), full_matrices=False)
        sub_v = subspace_hinge(U, Q_seen, Q_unseen, margin=subspace_margin)

        # (2) Partwise-hinge score
        sims = F.cosine_similarity(f.unsqueeze(0), P_seen, dim=1)
        pseudo = sims.argmax()
        part_v = partwise_hinge_loss_1v3(f.unsqueeze(0),
                                         P_seen, P_unseen,
                                         torch.tensor([pseudo], device=f.device),
                                         margin=partwise_margin)

        # (3) LDA-hinge score
        lda_v = lda_hinge_loss_seen_only(
            f.unsqueeze(0), P_seen, P_unseen,
            torch.tensor([pseudo], device=f.device),
            lda_margin, lda_bias
        )

        # (4) Anchor-margin score (mean hinge violation over anchors)
        dists = torch.norm(anchors - f.unsqueeze(0), dim=1)           # (A,)
        anchor_hinge = F.relu(anchor_margins - dists)                 # (A,)
        anchor_v = anchor_hinge.mean()                                # scalar

        # (5) Final weighted score
        score = alpha * sub_v + gamma * part_v + lda_lambda * lda_v + omega * anchor_v

        # (6) Decision
        decisions[i] = (score < margin_boundary)

    return decisions
    

# -----------------------------------------------------------------------------
# 11. Prototype classification (unchanged)
# -----------------------------------------------------------------------------
def classify_prototypes(F_cls, dec, P_seen, P_unseen, NUM_SEEN):
    B, _ = F_cls.shape
    preds = torch.zeros(B, dtype=torch.long, device=device)
    idx_s = dec.nonzero(as_tuple=True)[0]
    idx_u = (~dec).nonzero(as_tuple=True)[0]
    if idx_s.numel():
        sims_s = F.cosine_similarity(F_cls[idx_s].unsqueeze(1),
                                     P_seen.unsqueeze(0), dim=2)
        preds[idx_s] = sims_s.argmax(dim=1)
    if idx_u.numel():
        sims_u = F.cosine_similarity(F_cls[idx_u].unsqueeze(1),
                                     P_unseen.unsqueeze(0), dim=2)
        preds[idx_u] = sims_u.argmax(dim=1) + NUM_SEEN
    return preds

# -----------------------------------------------------------------------------
# 12. Dynamic margin computation (unchanged)
# -----------------------------------------------------------------------------


def compute_dynamic_margin(
    X_train, Y_train, labels_train,
    w_bin, alpha_bin, sigma_list, reg_param,
    P_seen, P_unseen,
    Q_seen, Q_unseen,
    alpha, gamma, lambda_lda, lda_bias,
    subspace_margin, partwise_margin, lda_margin,
    percentile=90
):
    """
    Computes:
      1) margin_value: the score threshold so that `percentile`% of seen-train have score ≤ threshold
      2) scores:         numpy array of all train-sample composite scores
      3) auc_train:     AUC of seen vs. unseen on these composite scores
    """
    # 1) get binary embeddings for all training samples
    F_bin_train = predict_F(w_bin, X_train, X_train, alpha_bin, sigma_list)
    
    scores = []
    y_true = (labels_train >= P_seen.size(0)).cpu().numpy().astype(int)

    for i, f in enumerate(F_bin_train):
        # 2a) subspace hinge
        U, _, _ = torch.linalg.svd(f.unsqueeze(1), full_matrices=False)
        sub_v = subspace_hinge(U, Q_seen, Q_unseen, margin=subspace_margin)

        # 2b) partwise hinge
        #part_v = partwise_hinge_loss_1v3(
        #    f.unsqueeze(0), P_seen, P_unseen,
        #    labels_train[i].unsqueeze(0),
        #    margin=partwise_margin
        #)
        part_v = partwise_hinge_loss_1v3(
            f.unsqueeze(0), P_seen, P_unseen, labels_train[i].unsqueeze(0),
            margin=partwise_margin,
            num_parts=17,
            focus_parts= None #range(12, 18)   # only parts 12,13,14,15,16,17
         )

        # 2c) LDA hinge (with learned bias)
        lda_v = lda_hinge_loss_seen_only(
            f.unsqueeze(0), P_seen, P_unseen,
            labels_train[i].unsqueeze(0),
            lda_margin, lda_bias
        )

        # 3) combined score
        ##  Lets forcefully nullify sub_v and part_v
        #alhpa=0
        #gamma=0
        scores.append((alpha * sub_v + gamma * part_v + lambda_lda * lda_v).item())

    scores = np.array(scores)

    # 4) percentile threshold on seen‐only
    seen_mask = (labels_train < P_seen.size(0)).cpu().numpy()
    margin_value = float(np.percentile(scores[seen_mask], percentile))

    # 5) train‐set AUC on the composite scores
    # auc_train = roc_auc_score(y_true, scores)

    return margin_value, scores
    
    
# --- LDA baseline on raw attributes ---
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import numpy as _np

def evaluate_lda_baseline(proto_file, test_attr_file, test_label_file, n_seen):
    # 1) load prototypes and label them seen(0)/unseen(1)
    P = _np.loadtxt(proto_file)                 # (N_classes, D_attr)
    proto_labels = _np.zeros(P.shape[0], dtype=int)
    proto_labels[n_seen:] = 1

    # 2) fit 1D‐LDA on the prototypes
    lda = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(P, proto_labels)

    # 3) load & project test attributes
    X_test_attr = _np.loadtxt(test_attr_file)   # (N_test, D_attr)
    proj = lda.transform(X_test_attr).ravel()   # (N_test,)

    # 4) load test labels and build ground‐truth seen/unseen mask
    true_labels = _np.loadtxt(test_label_file, dtype=int)
    y_true      = (true_labels >= n_seen).astype(int)  # 1=unseen

    # 5) find best threshold for binary accuracy
    from sklearn.metrics import roc_curve
    fpr, tpr, thresh = roc_curve(y_true, proj)
    best_idx      = _np.argmax(tpr + (1 - fpr))
    theta_opt     = thresh[best_idx]
    bin_pred = (proj > theta_opt).astype(int)

    # 6) binary accuracy, seen/unseen accuracy, HM
    bin_acc    = 100 * (bin_pred == y_true).mean()
    seen_mask  = (y_true == 0)
    unseen_mask= ~seen_mask
    seen_acc   = 100 * (bin_pred[seen_mask]  == y_true[seen_mask]).mean()
    unseen_acc = 100 * (bin_pred[unseen_mask]== y_true[unseen_mask]).mean()
    hm         = 2*seen_acc*unseen_acc/(seen_acc+unseen_acc+1e-12)

    metrics={
      'BinaryAcc':    bin_acc,
      'SeenAcc':      seen_acc,
      'UnseenAcc':    unseen_acc,
      'HarmonicMean': hm,
      'Threshold':    theta_opt
    }
    return metrics, bin_pred
# --------------MKL Binary Evaluation --------------------------------------------------------------


def evaluate_mkl_baseline_cv(proto_file,
                             test_attr_file,
                             test_label_file,
                             n_seen,
                             sigma_list,
                             C=1.0,
                             lam=0.1,
                             n_splits=5):
    # 1) load prototypes and label them seen(0)/unseen(1)
    P = _np.loadtxt(proto_file)                   # (N_classes, D_attr)
    proto_labels = _np.zeros(P.shape[0], dtype=int)
    proto_labels[n_seen:] = 1

    # 2) build full prototype–prototype kernels
    #    K_proto_list[k][i,j] = exp(-||P[i] - P[j]||^2 / (2*sigma_list[k]^2))
    K_proto_list = [
        skl_rbf_kernel(P, P, gamma=1.0/(2*s**2))
        for s in sigma_list
    ]

    # 3) cross‐validate to pick the best threshold on the prototypes
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    thresholds = []
    for train_idx, val_idx in skf.split(P, proto_labels):
        # training kernels for fold
        K_tr = [K[np.ix_(train_idx, train_idx)] for K in K_proto_list]
        y_tr = proto_labels[train_idx]
        # validation kernels for fold (cross kernels)
        K_val = [K[np.ix_(val_idx, train_idx)] for K in K_proto_list]
        y_val = proto_labels[val_idx]

        # train MKL on this fold’s prototypes
        mkl_cv = EasyMKL(learner=SVC(C=C, kernel='precomputed'),
            lam=lam
        )
        mkl_cv.fit(K_tr, y_tr)

        # get decision‐scores on the fold’s validation prototypes
        scores_val = mkl_cv.decision_function(K_val)
        fpr, tpr, thr = roc_curve(y_val, scores_val)
        best_idx = _np.argmax(tpr + (1 - fpr))
        thresholds.append(thr[best_idx])

    # average optimal threshold across folds
    theta_cv = _np.mean(thresholds)

    # 4) retrain MKL on all prototypes
    mkl_model = EasyMKL(learner=SVC(C=C, kernel='precomputed'),
        lam=lam
    )
    mkl_model.fit(K_proto_list, proto_labels)

    # 5) load & kernelize test embeddings vs. prototypes
    X_test = _np.loadtxt(test_attr_file)           # (N_test, D_attr)
    K_test_list = [
        skl_rbf_kernel(X_test, P, gamma=1.0/(2*s**2))
        for s in sigma_list
    ]

    # 6) compute test scores and threshold at theta_cv
    scores_test = mkl_model.decision_function(K_test_list)
    y_pred      = (scores_test > theta_cv).astype(int)

    # 7) load true test labels and evaluate
    true_labels = _np.loadtxt(test_label_file, dtype=int)
    y_true      = (true_labels >= n_seen).astype(int)  # 1=unseen
    bin_acc     = 100 * (y_pred == y_true).mean()
    seen_mask   = (y_true == 0)
    unseen_mask = ~seen_mask
    seen_acc    = 100 * (y_pred[seen_mask]   == y_true[seen_mask]).mean()
    unseen_acc  = 100 * (y_pred[unseen_mask] == y_true[unseen_mask]).mean()
    hm          = 2 * seen_acc * unseen_acc / (seen_acc + unseen_acc + 1e-12)

    metrics={
        'BinaryAcc':    bin_acc,
        'SeenAcc':      seen_acc,
        'UnseenAcc':    unseen_acc,
        'HarmonicMean': hm,
        'Threshold':    theta_cv
    }
    return metrics, y_pred

def evaluate_mkl_baseline(proto_file,
                          test_attr_file,
                          test_label_file,
                          n_seen,
                          mkl_model,
                          sigma_list):
    # 1) load prototypes and label them seen(0)/unseen(1)
    P = _np.loadtxt(proto_file)                   # (N_classes, D_attr)
    proto_labels = _np.zeros(P.shape[0], dtype=int)
    proto_labels[n_seen:] = 1

    # 2) load test attributes
    X_test = _np.loadtxt(test_attr_file)          # (N_test, D_attr)

    # 3) build list of kernel matrices between test samples and prototypes
    #    K_test_list[k][i,j] = exp(-||X_test[i] - P[j]||^2 / (2 * sigma_list[k]^2))
    K_test_list = [
        
        skl_rbf_kernel(X_test, P, gamma=1.0/(2*s**2))
        #rbf_kernel(P, P, gamma=1.0/(2*s**2))
        
        for s in sigma_list
    ]

    # 4) compute MKL decision scores on those precomputed kernels
    #    (this uses both mkl_model.beta_ and the internal SVM dual coefs)
    scores = mkl_model.decision_function(K_test_list)  # shape (N_test,)

    # 5) load true test labels and build ground‐truth seen/unseen mask
    true_labels = _np.loadtxt(test_label_file, dtype=int)
    y_true = (true_labels >= n_seen).astype(int)       # 1=unseen

    # 6) find best threshold θ to maximize binary accuracy
    fpr, tpr, thresh = roc_curve(y_true, scores)
    best_idx  = _np.argmax(tpr + (1 - fpr))
    theta_opt = thresh[best_idx]
    y_pred    = (scores > theta_opt).astype(int)

    # 7) compute metrics
    bin_acc     = 100 * (y_pred == y_true).mean()
    seen_mask   = (y_true == 0)
    unseen_mask = ~seen_mask
    seen_acc    = 100 * (y_pred[seen_mask]   == y_true[seen_mask]).mean()
    unseen_acc  = 100 * (y_pred[unseen_mask] == y_true[unseen_mask]).mean()
    hm          = 2 * seen_acc * unseen_acc / (seen_acc + unseen_acc + 1e-12)

    metrics={
        'BinaryAcc':    bin_acc,
        'SeenAcc':      seen_acc,
        'UnseenAcc':    unseen_acc,
        'HarmonicMean': hm,
        'Threshold':    theta_opt
    }
    return metrics, y_pred


def evaluate_lda_baseline_cv(proto_file, test_attr_file, test_label_file, n_seen, n_splits=5):
    # 1) load prototypes + labels
    P       = np.loadtxt(proto_file)                     # (C, D)
    y_proto = (np.arange(P.shape[0]) >= n_seen).astype(int)

    # 2) CV to pick θ maximizing HarmonicMean on prototypes
    skf    = StratifiedKFold(n_splits=n_splits,
                             shuffle=True,
                             random_state=0)
    thetas = []
    for tr, va in skf.split(P, y_proto):
        lda     = LinearDiscriminantAnalysis(n_components=1)
        lda.fit(P[tr], y_proto[tr])
        proj_va = lda.transform(P[va]).ravel()

        # compute ROC curve
        fpr, tpr, thr = roc_curve(y_proto[va], proj_va)
        tnr          = 1 - fpr

        # compute HM for each threshold
        hm_scores = 2 * tpr * tnr / (tpr + tnr + 1e-12)

        # pick threshold that maximizes HM
        best_idx  = np.argmax(hm_scores)
        thetas.append(thr[best_idx])

    theta_cv = float(np.mean(thetas))

    # 3) retrain LDA on all prototypes, apply to test
    lda    = LinearDiscriminantAnalysis(n_components=1)
    lda.fit(P, y_proto)
    X_test = np.loadtxt(test_attr_file)
    proj   = lda.transform(X_test).ravel()
    y_pred = (proj > theta_cv).astype(int)

    # 4) evaluate
    y_true      = (np.loadtxt(test_label_file, dtype=int) >= n_seen).astype(int)
    bin_acc     = 100 * (y_pred == y_true).mean()
    seen_mask   = (y_true == 0)
    unseen_mask = ~seen_mask
    seen_acc    = 100 * (y_pred[seen_mask]   == y_true[seen_mask]).mean()
    unseen_acc  = 100 * (y_pred[unseen_mask] == y_true[unseen_mask]).mean()
    hm_final    = 2 * seen_acc * unseen_acc / (seen_acc + unseen_acc + 1e-12)

    metrics={
        'BinaryAcc':    bin_acc,
        'SeenAcc':      seen_acc,
        'UnseenAcc':    unseen_acc,
        'HarmonicMean': hm_final,
        'Threshold':    theta_cv
    }

    return metrics, y_pred

import numpy as np

def nearest_neighbor_eval_array(proto_file,
                                test_emb_file,
                                test_label_file,
                                y_bin_pred,
                                n_seen):
    """
    Two‐stage 1‐NN classification under Euclidean & Cosine metrics,
    gated by the binary vote y_bin_pred.

    Parameters
    ----------
    proto_file : str
      Path to prototypes (C × D), with first n_seen = seen classes.
    test_emb_file : str
      Path to test embeddings (N_test × D).
    test_label_file : str
      Path to true test class labels (0…C−1), one int per line.
    y_bin_pred : array‐like of shape (N_test,)
      Your binary predictions: 0=seen, 1=unseen.
    n_seen : int
      Number of seen classes (so prototypes[n_seen:] are unseen).

    Returns
    -------
    dict with keys "Euclidean" and "Cosine", each mapping to
    a dict {"SeenAcc":…, "UnseenAcc":…} in percent.
    """
    P         = np.loadtxt(proto_file)                   # (C, D)
    X_test    = np.loadtxt(test_emb_file)                # (N_test, D)
    y_true_mc = np.loadtxt(test_label_file, dtype=int)   # (N_test,)
    y_bin     = np.asarray(y_bin_pred, dtype=int)
    C, D      = P.shape
    N_test    = X_test.shape[0]
    assert y_true_mc.shape[0] == N_test == y_bin.shape[0]

    # split prototypes
    P_seen     = P[:n_seen]
    P_unseen   = P[n_seen:]
    cls_seen   = np.arange(n_seen)
    cls_unseen = np.arange(n_seen, C)

    # placeholders
    y_pred_euc = np.empty(N_test, dtype=int)
    y_pred_cos = np.empty(N_test, dtype=int)

    # norms for cosine
    norm_seen   = np.linalg.norm(P_seen,   axis=1)
    norm_unseen = np.linalg.norm(P_unseen, axis=1)

    for i in range(N_test):
        x    = X_test[i]
        vote = y_bin[i]
        if vote == 0:
            cand, lbls, cnorm = P_seen,   cls_seen,   norm_seen
        else:
            cand, lbls, cnorm = P_unseen, cls_unseen, norm_unseen

        # Euclidean NN
        d_euc          = np.linalg.norm(cand - x, axis=1)
        y_pred_euc[i]  = lbls[np.argmin(d_euc)]

        # Cosine NN
        x_norm         = np.linalg.norm(x)
        sims           = (cand @ x) / (cnorm * x_norm + 1e-12)
        y_pred_cos[i]  = lbls[np.argmax(sims)]
    
    seen_classes   = np.arange(n_seen)
    unseen_classes = np.arange(n_seen, P.shape[0])

    def per_class_acc(y_true, y_pred, class_ids):
        accs = []
        for c in class_ids:
          mask = (y_true == c)
          if mask.sum() == 0:
                continue
          acc = (y_pred[mask] == y_true[mask]).mean()
          accs.append(acc)
        return 100.0 * np.mean(accs) if accs else 0.0

    #seen_mask   = (y_true_mc < n_seen)
    #unseen_mask = ~seen_mask

    #def acc(mask, y_true, y_pred):
     #   return float('nan') if not mask.any() else 100.0*(y_true[mask]==y_pred[mask]).mean()

    #return {
    #    'Euclidean': {
    #        'SeenAcc':   acc(seen_mask,   y_true_mc, y_pred_euc),
    #        'UnseenAcc': acc(unseen_mask, y_true_mc, y_pred_euc)
    #    },
    #    'Cosine': {
    #        'SeenAcc':   acc(seen_mask,   y_true_mc, y_pred_cos),
    #        'UnseenAcc': acc(unseen_mask, y_true_mc, y_pred_cos)
    #    }
    #}
    return {
    'Euclidean': {
        'SeenAcc':   per_class_acc(y_true_mc, y_pred_euc, seen_classes),
        'UnseenAcc': per_class_acc(y_true_mc, y_pred_euc, unseen_classes)
    },
    'Cosine': {
        'SeenAcc':   per_class_acc(y_true_mc, y_pred_cos, seen_classes),
        'UnseenAcc': per_class_acc(y_true_mc, y_pred_cos, unseen_classes)
    }
}

 
def per_class_accuracy(y_true, y_pred, class_list):
    accs = []
    for c in class_list:
        mask = (y_true == c)
        if mask.sum() == 0:
                continue
        acc = (y_pred[mask] == y_true[mask]).float().mean().item()
        accs.append(acc)
    return 100.0 * np.mean(accs) if accs else 0.0

# -----------------------------------------------------------------------------
# 13. MAIN
# -----------------------------------------------------------------------------


def main():
    # file paths
    train_feat   = "train_features.txt"
    train_labels = "train_class_labels.txt"
    proto_file   = "prototype.txt"
    test_feat    = "test_features.txt"
    test_labels  = "test_class_labels.txt"

    # hyperparams
    sigma_list     = [0.005,0.05,0.5,1.0,2.0,4.0,8.0,12.0,24.0,36.0]
    reg_param      = 0.1
    max_iter       = 1   # it have changed for exeriment from 24 to 1
    warmup_iters   = 6
    triplet_margin = 1.0
    loss_params_init = {
        "class_loss_weight": 0.5,
        "triplet_weight":    1.5,
        "center_loss_weight":0.0
    }
    subspace_margin = 0.5
    partwise_margin = 0.6
    lda_margin      = 0.24
    alpha_init      = 1.5
    gamma_init      = 1.5
    lambda_init     = 2.0
    omega_init      = 1.0
    rho_init        = 1.0
    steps_cls       = 12
    steps_bin       = 12
    lr_cls          = 0.001
    lr_bin          = 0.001
    n_components    = 3
    subspace_rank   = 3
    gmm_steps       = 50
    n_anchors       = 10
    NUM_SEEN        = 645

    best, anchor_margins, anchors = train_ADMM_GMMSubspace_AlphaGamma(
        train_feat, train_labels, proto_file,
        sigma_list, reg_param,
        max_iter, warmup_iters,
        triplet_margin, loss_params_init, None,
        subspace_margin, partwise_margin,
        alpha_init, gamma_init, lambda_init, omega_init, lda_margin,
        rho_init,
        steps_cls, steps_bin, lr_cls, lr_bin,
        n_components, subspace_rank, gmm_steps, n_anchors, NUM_SEEN
    )

    # ... rest of your main() (fitting alphas, testing, baselines) ...
    w_cls       = best["w_cls"]
    w_bin       = best["w_bin"]
    alpha       = best["alpha"].item()
    gamma       = best["gamma"].item()
    lambda_lda  = best["lambda"].item()
    lda_bias = best["lda_bias"].item()   
    print(" Training Done \n ")
    # RECOMPUTE Q_seen, Q_unseen
    P_all       = load_prototypes_102(proto_file)
    P_seen      = P_all[:NUM_SEEN]
    P_unseen    = P_all[NUM_SEEN:]
    means_s,_,_ = gmm_em(P_seen,   n_components, gmm_steps)
    Q_seen      = get_subspace_basis(means_s.T, rank=subspace_rank)
    means_u,_,_ = gmm_em(P_unseen, n_components, gmm_steps)
    Q_unseen    = get_subspace_basis(means_u.T, rank=subspace_rank)

    # FIT alphas
    X_train, Y_train, labels_train = load_data_102(
        train_feat, train_labels, proto_file, NUM_SEEN
    )
    alpha_bin = compute_alpha(w_bin, X_train, Y_train, sigma_list, reg_param)
    alpha_cls = compute_alpha(w_cls, X_train, Y_train, sigma_list, reg_param)

    # TEST
    X_test, labels_test = load_test_data_102(test_feat, test_labels)
    F_bin_test = predict_F(w_bin, X_test, X_train, alpha_bin, sigma_list,normalize=True)
    F_bin_np = F_bin_test.detach().cpu().numpy()
    np.savetxt("Modified_F_bin_test.txt", F_bin_np, fmt="%.6f")
    print("Wrote F_bin_test to F_bin_test.txt")
    # make sure it's on the CPU and in NumPy form
    
   
    #bias_lda     = non_smooth_params.lda_bias.item()
    F_cls_test = predict_F(w_cls, X_test, X_train, alpha_cls, sigma_list,normalize=True)
    F_cls_np = F_cls_test.detach().cpu().numpy()
    np.savetxt("Modified_F_cls_test.txt", F_cls_np, fmt="%.6f")
    print("Wrote F_cls_test to F_cls_test.txt")
      # 3) compute dynamic decision boundary (90th pct of seen violations)
    
   # after training & fitting alphas...
    
    boundary_margin, train_scores = compute_dynamic_margin(
                                    X_train, Y_train, labels_train,
                                    w_bin, alpha_bin, sigma_list, reg_param,
                                    P_seen, P_unseen,
                                    Q_seen, Q_unseen,
                                    alpha, gamma, lambda_lda, lda_bias,
                                    subspace_margin, partwise_margin, lda_margin,
                                    percentile=80
                                    )


     # 4) make your binary seen/unseen decisions (now passing the learned bias)
   # or non_smooth.lda_bias.item()
  
    #dec = binary_decision_old(F_bin_test,P_seen, P_unseen, Q_seen, Q_unseen, alpha, gamma, lambda_lda, lda_bias, subspace_margin, partwise_margin, lda_margin,boundary_margin)
    dec = binary_decision(F_bin_test, P_seen, P_unseen, Q_seen, Q_unseen,
                      alpha, gamma, lambda_lda, lda_bias, best["omega"].item(),
                      subspace_margin, partwise_margin, lda_margin,
                      anchor_margins, anchors,
                      boundary_margin)

    binary_acc = 100.0 * (dec == (labels_test < NUM_SEEN)).sum().item() / labels_test.size(0)
    F_cls_test = F_cls_test
    preds      = classify_prototypes(F_cls_test, dec, P_seen, P_unseen, NUM_SEEN)

    seen_mask   = labels_test < NUM_SEEN
    unseen_mask = ~seen_mask
    #seen_acc    = 100.0*((preds==labels_test)&seen_mask).sum().item()/max(1, seen_mask.sum().item())
    #unseen_acc  = 100.0*((preds==labels_test)&unseen_mask).sum().item()/max(1, unseen_mask.sum().item())
    P_all = load_prototypes_102(proto_file)
    seen_acc = per_class_accuracy(
    labels_test, preds,
    torch.arange(NUM_SEEN, device=labels_test.device)
    )
    unseen_acc = per_class_accuracy(
    labels_test, preds,
    torch.arange(NUM_SEEN, P_all.shape[0], device=labels_test.device)
    )

    hm          = 2*seen_acc*unseen_acc/(seen_acc+unseen_acc+1e-12)
    
    ###print(f"Composite-score AUC on train = {train_auc:.4f}")
    print(f"BinaryAcc=    {binary_acc:.2f}%")
    print(f"SeenAcc=      {seen_acc:.2f}%")
    print(f"UnseenAcc=    {unseen_acc:.2f}%")
    print(f"HarmonicMean= {hm:.2f}%")
        # ------------------------------------------------------------------
    # now run the pure‐LDA baseline on the raw attributes
    # ------------------------------------------------------------------
    train_feat   = "train_features.txt"
    train_labels = "train_class_labels.txt"
    proto_file   = "prototype.txt"
    test_feat    = "Modified_F_bin_test.txt"
    test_labels  = "test_class_labels.txt"

    # 2) LDA baseline but with CV‐tuned threshold
    NUM_SEEN=645
    print("\nLDA baseline with CV‐tuned threshold:")
    lda_cv_stats, y_pred = evaluate_lda_baseline_cv(
        proto_file,
        test_feat,
        test_labels,
        NUM_SEEN,
        n_splits=5      # or however many folds you like
    )
    for metric, value in lda_cv_stats.items():
        print(f"  {metric:>13s} = {value:.2f}")
    
    # 2) Now do the gated 1-NN evaluation
    test_feat    = "Modified_F_cls_test.txt"
    nn_results = nearest_neighbor_eval_array(
        proto_file,
        test_feat,
        test_labels,
        y_pred,
        NUM_SEEN
    )

    # 3) Print out seen/unseen accuracies
    print("\nTwo-stage 1-NN results --LDA-CV:")
    for metric, accs in nn_results.items():
        print(f"{metric} Distance:")
        print(f"  SeenAcc   = {accs['SeenAcc']:.2f}%")
        print(f"  UnseenAcc = {accs['UnseenAcc']:.2f}%")
    
    train_feat   = "train_features.txt"
    train_labels = "train_class_labels.txt"
    proto_file   = "prototype.txt"
    test_feat    = "Modified_F_bin_test.txt"
    test_labels  = "test_class_labels.txt"

    print("\nLDA‐on‐attributes baseline:")
    lda_stats,y_pred = evaluate_lda_baseline(
        proto_file,         # your prototype_sun.txt
        test_feat,          # here test_feat should point to sun_test_attributes.txt
        test_labels,        # and test_labels to sun_test_labels.txt
        NUM_SEEN            # e.g. 645
    )
    for k,v in lda_stats.items():
        print(f"  {k:>13s} = {v:.2f}")
    # 2) Now do the gated 1-NN evaluation
    test_feat    = "Modified_F_cls_test.txt"
    nn_results = nearest_neighbor_eval_array(
        proto_file,
        test_feat,
        test_labels,
        y_pred,
        NUM_SEEN
    )

    # 3) Print out seen/unseen accuracies
    print("\nTwo-stage 1-NN results --LDA-Baseline:")
    for metric, accs in nn_results.items():
        print(f"{metric} Distance:")
        print(f"  SeenAcc   = {accs['SeenAcc']:.2f}%")
        print(f"  UnseenAcc = {accs['UnseenAcc']:.2f}%")

    train_feat   = "train_features.txt"
    train_labels = "train_class_labels.txt"
    proto_file   = "prototype.txt"
    test_feat    = "Modified_F_bin_test.txt"
    test_labels  = "test_class_labels.txt"
    C   = 1.0   # SVM regularization
    lam = 0.1   # MKL regularization
    print("\nMKL baseline with CV‐tuned threshold:")
    mkl_binary_results,y_pred = evaluate_mkl_baseline_cv(
        proto_file,
        test_feat,
        test_labels,
        NUM_SEEN,
        sigma_list,
        C=C,
        lam=lam,
        n_splits=5
    )
    for metric, value in mkl_binary_results.items():
        print(f"  {metric:>13s} = {value:.2f}")
    # 2) Now do the gated 1-NN evaluation
    test_feat    = "Modified_F_cls_test.txt"
    nn_results = nearest_neighbor_eval_array(
        proto_file,
        test_feat,
        test_labels,
        y_pred,
        NUM_SEEN
    )

    # 3) Print out seen/unseen accuracies
    print("\nTwo-stage 1-NN results --MKL-CV:")
    for metric, accs in nn_results.items():
        print(f"{metric} Distance:")
        print(f"  SeenAcc   = {accs['SeenAcc']:.2f}%")
        print(f"  UnseenAcc = {accs['UnseenAcc']:.2f}%")


    train_feat   = "train_features.txt"
    train_labels = "train_class_labels.txt"
    proto_file   = "prototype.txt"
    test_feat    = "Modified_F_bin_test.txt"
    test_labels  = "test_class_labels.txt"
    print("\nMKL‐based classification on attributes:")
    # retrain a final MKL model on ALL prototypes
    P      = np.loadtxt(proto_file)
    y_proto= (np.arange(P.shape[0]) >= NUM_SEEN).astype(int)
    # Train MKL on prototypes only (square kernel)
    print("X_test_np shape:", X_test.shape)
    print("P shape:", P.shape)
    #Kp_train = [skl_rbf_kernel(X_test, P, gamma=1.0/(2*s**2)) for s in sigma_list]
    Kp_train = [skl_rbf_kernel(P, P, gamma=1.0/(2*s**2)) for s in sigma_list]
    mkl_model = EasyMKL(learner=SVC(C=C, kernel='precomputed'),lam=lam)
    mkl_model.fit(Kp_train, y_proto)
    # For evaluation, use the provided function which handles test kernels
    mkl_stats, y_pred = evaluate_mkl_baseline(
        proto_file,
        test_feat,
        test_labels,
        NUM_SEEN,
        mkl_model,
        sigma_list
    )
    for k, v in mkl_stats.items():
        print(f"  {k:>13s} = {v:.2f}")
    # 2) Now do the gated 1-NN evaluation
    test_feat    = "Modified_F_cls_test.txt"
    nn_results = nearest_neighbor_eval_array(
        proto_file,
        test_feat,
        test_labels,
        y_pred,
        NUM_SEEN
    )

    # 3) Print out seen/unseen accuracies
    print("\nTwo-stage 1-NN results --MKL-Baseline:")
    for metric, accs in nn_results.items():
        print(f"{metric} Distance:")
        print(f"  SeenAcc   = {accs['SeenAcc']:.2f}%")
        print(f"  UnseenAcc = {accs['UnseenAcc']:.2f}%")



if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("Exception in main:", e)
        sys.exit(1)

