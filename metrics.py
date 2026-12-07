import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report

from data import PetUnifiedDataset, SEED, N_CLASES, BATCH_SIZE, get_transforms


def bbox_xywh_to_xyxy(b):
    xc, yc, w, h = b.unbind(-1)
    return torch.stack([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], dim=-1)


def compute_iou(pred, target, eps=1e-7):
    p = bbox_xywh_to_xyxy(pred)
    t = bbox_xywh_to_xyxy(target)
    ix1, iy1 = torch.max(p[..., 0], t[..., 0]), torch.max(p[..., 1], t[..., 1])
    ix2, iy2 = torch.min(p[..., 2], t[..., 2]), torch.min(p[..., 3], t[..., 3])
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_p = (p[..., 2] - p[..., 0]).clamp(min=0) * (p[..., 3] - p[..., 1]).clamp(min=0)
    area_t = (t[..., 2] - t[..., 0]).clamp(min=0) * (t[..., 3] - t[..., 1]).clamp(min=0)
    return inter / (area_p + area_t - inter + eps)


def extraer_embeddings_pipeline(df_subset, encoder, detector, device, modo="full_image", margin=0.25):
    _, _, eval_tf = get_transforms()
    embs_list, labels_list, paths_list, boxes_pred_list, det_logits_list = [], [], [], [], []
    ds = PetUnifiedDataset(df_subset, transform=eval_tf)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    encoder.eval()
    detector.eval()

    with torch.no_grad():
        for imgs, labels, gt_boxes, paths in loader:
            imgs_dev = imgs.to(device)

            if modo == "raw_pixels":
                small = F.interpolate(imgs_dev, size=(32, 32), mode="bilinear", align_corners=False)
                flat = small.view(small.size(0), -1)
                flat = flat - flat.mean(dim=1, keepdim=True)
                emb = F.normalize(flat, p=2, dim=1)
                boxes_pred = [(0.0, 0.0, 1.0, 1.0)] * len(paths)

            elif modo == "hsv_hist":
                hists = []
                for p_str in paths:
                    pil_hsv = Image.open(p_str).convert("HSV").resize((64, 64))
                    arr = np.array(pil_hsv)
                    h, _ = np.histogramdd(arr.reshape(-1, 3), bins=(8, 8, 8), range=((0, 256), (0, 256), (0, 256)))
                    h = h.flatten().astype(np.float32)  # 8x8x8 = 512D
                    h /= (np.linalg.norm(h) + 1e-8)
                    hists.append(h)
                emb = torch.tensor(np.stack(hists), dtype=torch.float32, device=device)
                boxes_pred = [(0.0, 0.0, 1.0, 1.0)] * len(paths)

            elif modo == "full_image":
                emb = encoder(imgs_dev)
                boxes_pred = [(0.0, 0.0, 1.0, 1.0)] * len(paths)

            elif modo in ("center_crop", "detector_crop", "oracle_crop"):
                if modo == "detector_crop":
                    target_boxes, d_logits = detector(imgs_dev)
                    target_boxes = target_boxes.cpu().numpy()
                    det_logits_list.append(d_logits.cpu().numpy())
                elif modo == "oracle_crop":
                    target_boxes = gt_boxes.numpy()
                else:
                    target_boxes = np.tile(np.array([[0.5, 0.5, 0.6, 0.6]], dtype=np.float32), (len(paths), 1))

                cropped_tensors = []
                boxes_pred = []
                # Mismo margen aplicado a detector_crop, oracle_crop y center_crop para comparación justa
                scale_factor = (1.0 + margin) if modo in ("center_crop", "detector_crop", "oracle_crop") else 1.0

                for p_str, (xc, yc, bw, bh) in zip(paths, target_boxes):
                    pil_img = Image.open(p_str).convert("RGB")
                    W, H = pil_img.size
                    bw_m = min(1.0, bw * scale_factor)
                    bh_m = min(1.0, bh * scale_factor)
                    x1 = max(0, int((xc - bw_m / 2) * W))
                    y1 = max(0, int((yc - bh_m / 2) * H))
                    x2 = min(W, int((xc + bw_m / 2) * W))
                    y2 = min(H, int((yc + bh_m / 2) * H))

                    if (x2 - x1) < 16 or (y2 - y1) < 16:
                        crop = pil_img
                        boxes_pred.append((0.0, 0.0, 1.0, 1.0))
                    else:
                        crop = pil_img.crop((x1, y1, x2, y2))
                        boxes_pred.append((x1 / W, y1 / H, (x2 - x1) / W, (y2 - y1) / H))

                    cropped_tensors.append(eval_tf(crop))

                crop_batch = torch.stack(cropped_tensors).to(device)
                emb = encoder(crop_batch)

            embs_list.append(emb.cpu().numpy())
            labels_list.append(labels.numpy())
            paths_list.extend(paths)
            boxes_pred_list.extend(boxes_pred)

    det_logits_arr = np.concatenate(det_logits_list, axis=0) if det_logits_list else None
    return (
        np.concatenate(embs_list, axis=0),
        np.concatenate(labels_list, axis=0),
        paths_list,
        boxes_pred_list,
        det_logits_arr
    )


def evaluar_retrieval(
    q_embs, q_labels, g_embs, g_labels,
    metrica="cosine", ks=(1, 5, 10), n_boot=1000, seed=SEED, exclude_self=False
):
    if metrica == "cosine":
        sim_matrix = np.matmul(q_embs, g_embs.T)
    elif metrica == "euclidean":
        dists = np.linalg.norm(q_embs[:, None, :] - g_embs[None, :, :], axis=-1)
        sim_matrix = -dists
    elif metrica == "random":
        rng_rand = np.random.default_rng(seed)
        sim_matrix = rng_rand.random((len(q_labels), len(g_labels)))

    if exclude_self:
        np.fill_diagonal(sim_matrix, -np.inf)

    ranked_indices = np.argsort(-sim_matrix, axis=1)
    if exclude_self:
        ranked_indices = ranked_indices[:, :-1]

    hit_rates = {k: [] for k in ks}
    true_recalls = {k: [] for k in ks}
    precisions = {k: [] for k in ks}
    aps = []
    ap_por_clase = {c: [] for c in range(N_CLASES)}

    for i in range(len(q_labels)):
        q_cls = q_labels[i]
        order = ranked_indices[i]
        matches = (g_labels[order] == q_cls).astype(np.float32)
        n_rel = matches.sum()

        for k in ks:
            top_k = matches[:k]
            hit_rates[k].append(1.0 if top_k.sum() > 0 else 0.0)
            precisions[k].append(top_k.mean())
            true_recalls[k].append(float(top_k.sum() / n_rel) if n_rel > 0 else 0.0)

        if n_rel > 0:
            cum_hits = np.cumsum(matches)
            ranks = np.arange(1, len(matches) + 1)
            ap = (cum_hits / ranks * matches).sum() / n_rel
        else:
            ap = 0.0
        aps.append(ap)
        ap_por_clase[q_cls].append(ap)

    aps_arr = np.array(aps)
    rng = np.random.default_rng(seed)
    boot_means = [rng.choice(aps_arr, size=len(aps_arr), replace=True).mean() for _ in range(n_boot)]
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    res = {
        "mAP": float(aps_arr.mean()),
        "mAP_CI95": f"[{ci_low:.4f}, {ci_high:.4f}]",
        "HitRate@1": float(np.mean(hit_rates[1])),
        "HitRate@5": float(np.mean(hit_rates[5])),
        "HitRate@10": float(np.mean(hit_rates[10])),
        "Precision@5": float(np.mean(precisions[5])),
        "Recall@10": float(np.mean(true_recalls[10])),
    }
    class_map = {c: float(np.mean(vals)) for c, vals in ap_por_clase.items() if len(vals) > 0}
    return res, sim_matrix, ranked_indices, class_map, aps_arr


def delta_map_ci(ap_a, ap_b, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    d = ap_a - ap_b
    boots = [rng.choice(d, len(d), replace=True).mean() for _ in range(n)]
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(ci_low), float(ci_high)


def generar_reporte_razas(q_lbl, g_lbl, rank_idx, class_map, df_ref, idx_to_class):
    pred_top1 = g_lbl[rank_idx[:, 0]]
    pred_top5_vote = []
    for i in range(len(q_lbl)):
        top5_classes = g_lbl[rank_idx[i, :5]]
        vals, counts = np.unique(top5_classes, return_counts=True)
        pred_top5_vote.append(vals[np.argmax(counts)])
    pred_top5_vote = np.array(pred_top5_vote)

    target_names = [idx_to_class[i] for i in range(N_CLASES)]
    rep_dict = classification_report(q_lbl, pred_top5_vote, target_names=target_names, output_dict=True, zero_division=0)

    filas = []
    for c_id in range(N_CLASES):
        r_name = idx_to_class[c_id]
        sp = df_ref[df_ref["cls_id"] == c_id]["species"].iloc[0]
        filas.append({
            "ID": c_id,
            "Raza": r_name,
            "Especie": sp,
            "Precision": rep_dict[r_name]["precision"],
            "Recall": rep_dict[r_name]["recall"],
            "F1": rep_dict[r_name]["f1-score"],
            "AP_Retrieval": class_map.get(c_id, 0.0),
            "Soporte_Query": int(rep_dict[r_name]["support"])
        })
    df_razas = pd.DataFrame(filas).sort_values("AP_Retrieval", ascending=False).reset_index(drop=True)
    return df_razas, rep_dict, pred_top1, pred_top5_vote
