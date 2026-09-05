#!/usr/bin/env python3
"""Baseline diagnostic: per-keypoint error analysis for pretrained KMOPS.

Runs the pretrained model (same inference path as evaluate.py), matches each
prediction to a ground-truth object with the repo's own matcher
(`match_iou`, per-class greedy by score, as in Pose6DValidator.add_result),
then compares predicted vs GT keypoints.

GT 2D keypoints are obtained by projecting GT 3D keypoints with the sample's
projection matrices (`project_3d_to_2d_batch`) -- never by index assumption.

Outputs (under --out_dir):
  per_keypoint.csv, per_object.csv, summary.json, vis/*.png

This script does NOT modify the model: no uncertainty head, no SVD change,
no loss change, no retraining.
"""

import argparse
import csv
import json
import math
import os

import numpy as np
import torch
import tqdm
from omegaconf import DictConfig, OmegaConf

from kmops import build_model
from dataset import build_dataset
from evaluators.pose6d_validator import match_iou, compute_rt_error_batch
from utils.util import project_3d_to_2d_batch
from utils.vis import norm_image, torch_img_to_numpy_img, plot_joints

try:
    import cv2
except ImportError:
    cv2 = None

torch.set_float32_matmul_precision("high")

CONF_BUCKETS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
HIGH_CONF = 0.8
VIS_CONF_HIGH = 0.7
VIS_CONF_LOW = 0.4


def bucket_index(conf):
    for i, (lo, hi) in enumerate(CONF_BUCKETS):
        if conf < hi or i == len(CONF_BUCKETS) - 1:
            return i
    return len(CONF_BUCKETS) - 1


def inference(KMOPS, samples, targets, device):
    """Same inference path as evaluate.py, but keeps 2D/3D keypoints."""
    with torch.no_grad():
        out = KMOPS(samples.to(device))
    out = KMOPS.postprocess(out, targets["ori_shape"])

    results = []
    for i in range(len(targets["kpts_3d"])):
        scores = out["score"][i]
        labels = out["label"][i]
        k2d_l = out["kpts_l"][i]
        k2d_r = out["kpts_r"][i]
        conf = out["conf"][i]

        PL = targets["proj_matrix_l"][i].to(torch.float32)
        PR = targets["proj_matrix_r"][i].to(torch.float32)
        baseline = targets["baseline"][i].to(torch.float32)

        k3d = KMOPS.reprojection(PL, PR, baseline, k2d_l, k2d_r)
        preds = KMOPS.posefitting(k3d, conf)

        gt_k3d = targets["kpts_3d"][i]
        gts = KMOPS.posefitting(gt_k3d)

        img_path = targets["img_path"][i]
        if isinstance(img_path, (list, tuple)):
            img_path = img_path[0]

        results.append({
            "image_id": os.path.basename(str(img_path)),
            "scores": scores, "labels": labels,
            "k2d_l": k2d_l, "k2d_r": k2d_r, "conf": conf, "k3d": k3d,
            "pred_RTs": np.asarray(preds["poses"], dtype=np.float32),
            "pred_scales": np.asarray(preds["scales"], dtype=np.float32),
            "gt_k3d": gt_k3d,
            "gt_labels": targets["labels"][i],
            "gt_RTs": np.asarray(gts["poses"], dtype=np.float32),
            "gt_scales": np.asarray(gts["scales"], dtype=np.float32),
            "PL": PL, "PR": PR,
        })
    return results


def match_sample(res, synset_names, iou_thr, match_score_th, min_score):
    """Per-class greedy IoU matching, same semantics as Pose6DValidator."""
    gt_ids = np.asarray(res["gt_labels"].cpu().numpy(), dtype=np.int32)
    pr_ids = np.asarray(res["labels"].cpu().numpy(), dtype=np.int32)
    pr_sc = np.asarray(res["scores"].cpu().numpy(), dtype=np.float32)
    keep = pr_sc >= min_score

    pairs = []  # (pred_pos, gt_pos)
    for cid in np.unique(np.concatenate([gt_ids, pr_ids[keep]])):
        m_gt = np.where(gt_ids == cid)[0]
        m_pr = np.where((pr_ids == cid) & keep)[0]
        if len(m_gt) == 0 or len(m_pr) == 0:
            continue
        gm, pm, indices = match_iou(
            gt_ids[m_gt], res["gt_RTs"][m_gt], res["gt_scales"][m_gt],
            pr_ids[m_pr], res["pred_RTs"][m_pr], res["pred_scales"][m_pr],
            pr_sc[m_pr], [iou_thr], match_score_th, synset_names)
        # NOTE: match_iou stores matches in a float array (-1 * np.ones),
        # so the matched gt position must be cast to int before indexing.
        for i_sorted, j in enumerate(pm[0]):
            j = int(j)
            if j >= 0:
                pairs.append((m_pr[indices[i_sorted]], m_gt[j]))
    # deterministic order: by score desc
    pairs.sort(key=lambda p: -pr_sc[p[0]])
    return pairs, gt_ids, pr_ids, pr_sc


def render_vis(img_l_np, img_r_np, pred_l, pred_r, gt_l, gt_r, header):
    """Draw pred (green) vs GT (red) keypoints on the stereo pair."""
    left = img_l_np.copy()
    right = img_r_np.copy()
    plot_joints(left, np.asarray(pred_l), c=(0, 255, 0))
    plot_joints(left, np.asarray(gt_l), c=(0, 0, 255))
    plot_joints(right, np.asarray(pred_r), c=(0, 255, 0))
    plot_joints(right, np.asarray(gt_r), c=(0, 0, 255))
    for (pl, gl) in zip(np.asarray(pred_l), np.asarray(gt_l)):
        cv2.line(left, (int(pl[0]), int(pl[1])),
                 (int(gl[0]), int(gl[1])), (0, 255, 255), 1)
    for (pr, gr) in zip(np.asarray(pred_r), np.asarray(gt_r)):
        cv2.line(right, (int(pr[0]), int(pr[1])),
                 (int(gr[0]), int(gr[1])), (0, 255, 255), 1)
    canvas = np.hstack((left, right))
    y = 20
    for line in header:
        cv2.putText(canvas, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
        y += 20
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wandb_folder", required=True,
                    help="run folder with config.yaml + weight/last.ckpt")
    ap.add_argument("--out_dir", default="outputs/keypoint_analysis")
    ap.add_argument("--iou_thr", type=float, default=0.25,
                    help="3D-IoU threshold for a correct pred-GT match")
    ap.add_argument("--match_score_th", type=float, default=0.1,
                    help="min IoU to consider in matching (repo default 0.1)")
    ap.add_argument("--min_score", type=float, default=0.0,
                    help="drop predictions below this detection score")
    ap.add_argument("--max_batches", type=int, default=None,
                    help="limit batches (smoke test)")
    ap.add_argument("--vis_fail", type=int, default=8)
    ap.add_argument("--vis_good", type=int, default=3)
    ap.add_argument("--vis_low", type=int, default=3)
    ap.add_argument("--no_vis", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vis_dir = os.path.join(args.out_dir, "vis")
    if not args.no_vis:
        os.makedirs(vis_dir, exist_ok=True)

    cfg = OmegaConf.load(os.path.join(args.wandb_folder, "config.yaml"))
    print(cfg)
    names = cfg.dataset.names
    if isinstance(names, DictConfig):
        names = OmegaConf.to_container(names, resolve=True)
    synset_names = list(names.values())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    KMOPS = build_model(cfg)
    loader = build_dataset(cfg, "val")
    ckpt = torch.load(os.path.join(args.wandb_folder, "weight", "last.ckpt"),
                      map_location=device, weights_only=False)["state_dict"]
    KMOPS.load_state_dict(
        {k.replace("model.", ""): v for k, v in ckpt.items()}, strict=True)
    KMOPS = KMOPS.eval().to(device)

    kp_path = os.path.join(args.out_dir, "per_keypoint.csv")
    ob_path = os.path.join(args.out_dir, "per_object.csv")
    kp_f = open(kp_path, "w", newline="")
    ob_f = open(ob_path, "w", newline="")
    kp_w = csv.writer(kp_f)
    ob_w = csv.writer(ob_f)
    kp_w.writerow(["image_id", "sample_index", "gt_idx", "pred_idx",
                   "class_id", "class_name", "det_score", "keypoint_id",
                   "conf", "uL_pred", "vL_pred", "uR_pred", "vR_pred",
                   "disp_pred", "uL_gt", "vL_gt", "uR_gt", "vR_gt",
                   "disp_gt", "x_pred", "y_pred", "z_pred",
                   "x_gt", "y_gt", "z_gt", "err_2d_left", "err_2d_right",
                   "err_2d_mean", "disp_err", "err_3d",
                   "rot_err_deg", "trans_err_cm"])
    ob_w.writerow(["image_id", "sample_index", "gt_idx", "pred_idx",
                   "class_id", "class_name", "det_score",
                   "rot_err_deg", "trans_err_cm", "mean_conf",
                   "mean_err_2d_left", "mean_err_2d_right", "mean_err_2d",
                   "mean_disp_err", "mean_err_3d", "max_err_3d",
                   "num_kpts", "vis_path"])

    n_images = n_gt = n_pred = n_match = 0
    s_2d = s_2d_l = s_2d_r = s_disp = s_3d = 0.0
    s_rot = s_trans = 0.0
    n_kp = 0
    buckets = [{"count": 0, "s_2d": 0.0, "s_disp": 0.0, "s_3d": 0.0}
               for _ in CONF_BUCKETS]
    conf_list, err3d_list = [], []
    sx = sy = sxx = syy = sxy = 0.0  # Pearson(conf, err3d)
    fail_pool, good_pool, low_pool = [], [], []
    vis_counter = 0
    # Pools hold rendered images; trim to POOL_CAP best so memory stays flat.
    # Trimming keeps the global top/lowest by the same rank used at save time,
    # so the final top-N selection is unaffected.
    POOL_CAP = 200
    POOL_TRIM_AT = 500

    can_vis = (cv2 is not None) and not args.no_vis
    if not can_vis and not args.no_vis:
        print("[warn] cv2 not available, skipping visualizations")

    for bi, (bs, bt) in tqdm.tqdm(enumerate(loader), total=len(loader)):
        if args.max_batches is not None and bi >= args.max_batches:
            break
        outputs = inference(KMOPS, bs, bt, device)
        batch_img_l, batch_img_r, _ = bs.decompose()
        for idx, res in enumerate(outputs):
            sample_index = bi * loader.batch_size + idx
            n_images += 1
            n_gt += len(res["gt_labels"])
            n_pred += len(res["scores"])
            pairs, gt_ids, pr_ids, pr_sc = match_sample(
                res, synset_names, args.iou_thr,
                args.match_score_th, args.min_score)
            if not pairs:
                continue
            # pose errors for matched pairs (reuse repo metric, deg + cm)
            pr_m = np.stack([res["pred_RTs"][p] for p, _ in pairs])
            gt_m = np.stack([res["gt_RTs"][g] for _, g in pairs])
            gt_ids_m = np.array([gt_ids[g] for _, g in pairs])
            errs = compute_rt_error_batch(pr_m, gt_m, gt_ids_m, synset_names)

            need_img = can_vis
            if need_img:
                with torch.no_grad():
                    il = torch_img_to_numpy_img(
                        norm_image(batch_img_l[idx].clone()))
                    ir = torch_img_to_numpy_img(
                        norm_image(batch_img_r[idx].clone()))
                il = il[..., ::-1].copy()
                ir = ir[..., ::-1].copy()

            for rank, (p, g) in enumerate(pairs):
                rot_err = float(errs[rank, rank, 0])
                trans_err = float(errs[rank, rank, 1])
                cid = int(gt_ids[g])
                cname = synset_names[cid]
                score = float(pr_sc[p])
                n_match += 1
                s_rot += rot_err
                s_trans += trans_err

                with torch.no_grad():
                    gt_l = project_3d_to_2d_batch(
                        res["gt_k3d"][g].unsqueeze(0).float(),
                        res["PL"].unsqueeze(0).float()).squeeze(0)
                    gt_r = project_3d_to_2d_batch(
                        res["gt_k3d"][g].unsqueeze(0).float(),
                        res["PR"].unsqueeze(0).float()).squeeze(0)
                pred_l = res["k2d_l"][p].float()
                pred_r = res["k2d_r"][p].float()
                pred_3d = res["k3d"][p].float()
                gt_3d = res["gt_k3d"][g].float()
                conf = res["conf"][p].float().reshape(-1)
                K = pred_l.shape[0]

                disp_pred = (pred_l[:, 0] - pred_r[:, 0]).numpy()
                disp_gt = (gt_l[:, 0] - gt_r[:, 0]).numpy()
                e_l = torch.norm(pred_l - gt_l, dim=1).numpy()
                e_r = torch.norm(pred_r - gt_r, dim=1).numpy()
                e_3d = torch.norm(pred_3d - gt_3d, dim=1).numpy()
                d_e = np.abs(disp_pred - disp_gt)
                conf_np = conf.numpy()

                row_s2d = row_sde = row_se3 = row_sel = row_ser = 0.0
                for k in range(K):
                    c = float(conf_np[k])
                    e2 = float((e_l[k] + e_r[k]) / 2)
                    kp_w.writerow([
                        res["image_id"], sample_index, g, p, cid, cname,
                        f"{score:.6f}", k, f"{c:.6f}",
                        f"{pred_l[k, 0]:.3f}", f"{pred_l[k, 1]:.3f}",
                        f"{pred_r[k, 0]:.3f}", f"{pred_r[k, 1]:.3f}",
                        f"{disp_pred[k]:.3f}",
                        f"{gt_l[k, 0]:.3f}", f"{gt_l[k, 1]:.3f}",
                        f"{gt_r[k, 0]:.3f}", f"{gt_r[k, 1]:.3f}",
                        f"{disp_gt[k]:.3f}",
                        f"{pred_3d[k, 0]:.6f}", f"{pred_3d[k, 1]:.6f}",
                        f"{pred_3d[k, 2]:.6f}",
                        f"{gt_3d[k, 0]:.6f}", f"{gt_3d[k, 1]:.6f}",
                        f"{gt_3d[k, 2]:.6f}",
                        f"{e_l[k]:.3f}", f"{e_r[k]:.3f}", f"{e2:.3f}",
                        f"{d_e[k]:.3f}", f"{e_3d[k]:.6f}",
                        f"{rot_err:.3f}", f"{trans_err:.3f}"])
                    n_kp += 1
                    s_2d += e2
                    s_2d_l += float(e_l[k])
                    s_2d_r += float(e_r[k])
                    s_disp += float(d_e[k])
                    s_3d += float(e_3d[k])
                    b = bucket_index(c)
                    buckets[b]["count"] += 1
                    buckets[b]["s_2d"] += e2
                    buckets[b]["s_disp"] += float(d_e[k])
                    buckets[b]["s_3d"] += float(e_3d[k])
                    conf_list.append(c)
                    err3d_list.append(float(e_3d[k]))
                    sx += c
                    sy += float(e_3d[k])
                    sxx += c * c
                    syy += float(e_3d[k]) ** 2
                    sxy += c * float(e_3d[k])
                    row_s2d += e2
                    row_sde += float(d_e[k])
                    row_se3 += float(e_3d[k])
                    row_sel += float(e_l[k])
                    row_ser += float(e_r[k])

                mean_conf = float(conf_np.mean())
                mean_e3d = float(e_3d.mean())
                vis_path = ""
                if need_img:
                    header = [
                        f"{res['image_id']} pred={p} gt={g} {cname}"
                        f" score={score:.2f}",
                        f"mean_conf={mean_conf:.2f}"
                        f" mean_err3d={mean_e3d:.4f}m"
                        f" rot={rot_err:.1f}deg t={trans_err:.1f}cm",
                    ]
                    img = render_vis(il, ir, pred_l.numpy(), pred_r.numpy(),
                                     gt_l.numpy(), gt_r.numpy(), header)
                    entry = (mean_e3d, vis_counter, img, {
                        "sample_index": sample_index, "pred_idx": int(p),
                        "gt_idx": int(g), "mean_conf": mean_conf,
                        "mean_err_3d": mean_e3d})
                    vis_counter += 1
                    if mean_conf >= VIS_CONF_HIGH:
                        fail_pool.append(entry)
                        good_pool.append(entry)
                    elif mean_conf < VIS_CONF_LOW:
                        low_pool.append(entry)
                ob_w.writerow([
                    res["image_id"], sample_index, g, p, cid, cname,
                    f"{score:.6f}", f"{rot_err:.3f}", f"{trans_err:.3f}",
                    f"{mean_conf:.6f}",
                    f"{row_sel / K:.3f}", f"{row_ser / K:.3f}",
                    f"{row_s2d / K:.3f}", f"{row_sde / K:.3f}",
                    f"{row_se3 / K:.6f}", f"{float(e_3d.max()):.6f}",
                    K, vis_path])

        if can_vis:
            if len(fail_pool) > POOL_TRIM_AT:
                fail_pool.sort(key=lambda e: -e[0])
                del fail_pool[POOL_CAP:]
            if len(good_pool) > POOL_TRIM_AT:
                good_pool.sort(key=lambda e: e[0])
                del good_pool[POOL_CAP:]
            if len(low_pool) > POOL_TRIM_AT:
                low_pool.sort(key=lambda e: -e[0])
                del low_pool[POOL_CAP:]

    kp_f.close()
    ob_f.close()

    def mean(x, n):
        return x / n if n else 0.0

    # Pearson(conf, err3d)
    denom = math.sqrt(max((n_kp * sxx - sx * sx) * (n_kp * syy - sy * sy), 0))
    pearson = (n_kp * sxy - sx * sy) / denom if denom > 0 else 0.0

    err_sorted = sorted(err3d_list)
    p90 = err_sorted[int(0.9 * (len(err_sorted) - 1))] if err_sorted else 0.0
    n_hc = sum(1 for c in conf_list if c >= HIGH_CONF)
    n_hc_he = sum(1 for c, e in zip(conf_list, err3d_list)
                  if c >= HIGH_CONF and e >= p90)
    max_hc = max((e for c, e in zip(conf_list, err3d_list)
                  if c >= HIGH_CONF), default=0.0)

    # save visualizations: worst high-conf failures first
    vis_saved = {"fail": [], "good": [], "lowconf": []}
    if can_vis:
        fail_pool.sort(key=lambda e: -e[0])
        good_pool.sort(key=lambda e: e[0])
        low_pool.sort(key=lambda e: -e[0])
        for name, pool, n in [("fail", fail_pool, args.vis_fail),
                              ("good", good_pool, args.vis_good),
                              ("lowconf", low_pool, args.vis_low)]:
            for _, _, img, meta in pool[:n]:
                fn = (f"{name}_{len(vis_saved[name]):02d}"
                      f"_s{meta['sample_index']}"
                      f"_p{meta['pred_idx']}_g{meta['gt_idx']}.png")
                cv2.imwrite(os.path.join(vis_dir, fn), img)
                vis_saved[name].append(os.path.join("vis", fn))

    summary = {
        "wandb_folder": args.wandb_folder,
        "iou_thr": args.iou_thr,
        "match_score_th": args.match_score_th,
        "min_score": args.min_score,
        "n_images": n_images,
        "n_gt_objects": n_gt,
        "n_pred_objects": n_pred,
        "n_matched_objects": n_match,
        "n_keypoints": n_kp,
        "mean_2d_error": mean(s_2d, n_kp),
        "mean_2d_error_left": mean(s_2d_l, n_kp),
        "mean_2d_error_right": mean(s_2d_r, n_kp),
        "mean_disparity_error": mean(s_disp, n_kp),
        "mean_3d_error": mean(s_3d, n_kp),
        "mean_rotation_error": mean(s_rot, n_match),
        "mean_translation_error": mean(s_trans, n_match),
        "units": {"2d": "pixels", "disparity": "pixels",
                  "3d": "meters", "rotation": "degrees",
                  "translation": "cm"},
        "pearson_conf_err3d": pearson,
        "by_confidence_bucket": [
            {"range": f"{lo:.1f}-{hi:.1f}",
             "count": b["count"],
             "mean_2d_error": mean(b["s_2d"], b["count"]),
             "mean_disparity_error": mean(b["s_disp"], b["count"]),
             "mean_3d_error": mean(b["s_3d"], b["count"])}
            for b, (lo, hi) in zip(buckets, CONF_BUCKETS)],
        "key_question": {
            "high_conf_thr": HIGH_CONF,
            "p90_err3d": p90,
            "n_high_conf_keypoints": n_hc,
            "n_high_conf_and_high_err": n_hc_he,
            "max_err3d_at_high_conf": max_hc,
            "exists_highconf_higherr": bool(n_hc_he > 0),
        },
        "vis": vis_saved,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(f"[ok] wrote {kp_path}, {ob_path}, summary.json")


if __name__ == "__main__":
    main()
