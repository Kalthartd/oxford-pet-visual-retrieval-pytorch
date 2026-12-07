import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

from model import PetEncoderCNN, PetDetectorOnEncoder
from data import SEED, N_CLASES, EMBEDDING_DIM, seed_everything, preparar_dataframes
from metrics import (
    extraer_embeddings_pipeline, evaluar_retrieval, delta_map_ci, generar_reporte_razas
)


def seleccionar_en_validacion(df_val, enc, det, device, cfg_path="checkpoints/config.json"):
    best_margin, best_val_map_crop = 0.25, -1.0
    for m_cand in [0.0, 0.10, 0.15, 0.25, 0.35, 0.50]:
        v_emb, v_lbl, _, _, _ = extraer_embeddings_pipeline(df_val, enc, det, device, modo="detector_crop", margin=m_cand)
        m_res, _, _, _, _ = evaluar_retrieval(v_emb, v_lbl, v_emb, v_lbl, n_boot=200, exclude_self=True)
        print(f"  [Val LOO] Margin={m_cand:.2f} -> mAP={m_res['mAP']:.4f}")
        if m_res["mAP"] > best_val_map_crop:
            best_val_map_crop = m_res["mAP"]
            best_margin = m_cand

    v_full, v_lbl, _, _, _ = extraer_embeddings_pipeline(df_val, enc, det, device, modo="full_image")
    val_res_full, _, _, _, _ = evaluar_retrieval(v_full, v_lbl, v_full, v_lbl, n_boot=200, exclude_self=True)

    v_crop, _, _, _, _ = extraer_embeddings_pipeline(df_val, enc, det, device, modo="detector_crop", margin=best_margin)
    val_res_crop, _, _, _, _ = evaluar_retrieval(v_crop, v_lbl, v_crop, v_lbl, n_boot=200, exclude_self=True)

    best_alpha, best_val_map_ens = 0.7, -1.0
    for alpha in [0.3, 0.4, 0.5, 0.6, 0.7, 0.9]:
        v_f = F.normalize(torch.tensor((1 - alpha) * v_full + alpha * v_crop), p=2, dim=1).numpy()
        m_f, _, _, _, _ = evaluar_retrieval(v_f, v_lbl, v_f, v_lbl, n_boot=200, exclude_self=True)
        print(f"  [Val LOO] Fusión alpha={alpha:.1f} -> mAP={m_f['mAP']:.4f}")
        if m_f["mAP"] > best_val_map_ens:
            best_val_map_ens = m_f["mAP"]
            best_alpha = alpha

    val_candidates = {
        "full_image": val_res_full["mAP"],
        "detector_crop": val_res_crop["mAP"],
        "ensemble_full_crop": best_val_map_ens
    }
    best_mode = max(val_candidates, key=val_candidates.get)
    cfg = {"margin": best_margin, "alpha": best_alpha, "mode": best_mode}
    os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"-> Configuración guardada en '{cfg_path}': {cfg}")
    return cfg


def main():
    parser = argparse.ArgumentParser(description="Evaluación completa de Retrieval y Ablaciones")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--select", action="store_true", help="Ejecuta barrido en Val y guarda checkpoints/config.json")
    parser.add_argument("--margin", type=float, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    args = parser.parse_args()

    seed_everything(SEED)
    os.makedirs("resultados", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df_train, df_val, df_test_oficial, df_query, df_gallery, idx_to_class = preparar_dataframes()

    enc = PetEncoderCNN(EMBEDDING_DIM).to(device)
    enc.load_state_dict(torch.load("checkpoints/best_encoder.pt", map_location=device))
    enc.eval()

    det = PetDetectorOnEncoder(enc, N_CLASES).to(device)
    det.load_state_dict(torch.load("checkpoints/best_detector.pt", map_location=device))
    det.eval()

    cfg_path = "checkpoints/config.json"
    if args.select:
        cfg = seleccionar_en_validacion(df_val, enc, det, device, cfg_path=cfg_path)
    else:
        if not os.path.exists(cfg_path):
            raise FileNotFoundError(
                "No existe checkpoints/config.json. Ejecuta primero la selección en validación "
                "(celda 4 del notebook o 'python evaluate.py --split val --select')."
            )
        with open(cfg_path, "r") as f:
            cfg = json.load(f)

    margin = args.margin if args.margin is not None else cfg["margin"]
    alpha = args.alpha if args.alpha is not None else cfg["alpha"]

    is_val = (args.split == "val")
    df_q = df_val if is_val else df_query
    df_g = df_val if is_val else df_gallery

    experimentos, cache, aps_dict = {}, {}, {}

    q_rnd, q_lbl, _, _, _ = extraer_embeddings_pipeline(df_q, enc, det, device, modo="full_image")
    g_rnd, g_lbl, _, _, _ = extraer_embeddings_pipeline(df_g, enc, det, device, modo="full_image")
    experimentos["random"], _, _, _, aps_dict["random"] = evaluar_retrieval(
        q_rnd, q_lbl, g_rnd, g_lbl, metrica="random", exclude_self=is_val
    )

    for modo in ["raw_pixels", "hsv_hist", "full_image", "center_crop", "detector_crop"]:
        qe, ql, qp, qb, _ = extraer_embeddings_pipeline(df_q, enc, det, device, modo=modo, margin=margin)
        ge, gl, gp, gb, _ = extraer_embeddings_pipeline(df_g, enc, det, device, modo=modo, margin=margin)
        m, sim, r_idx, c_map, aps_q = evaluar_retrieval(qe, ql, ge, gl, metrica="cosine", exclude_self=is_val)
        experimentos[modo] = m
        aps_dict[modo] = aps_q
        cache[modo] = {"q_emb": qe, "g_emb": ge, "q_lbl": ql, "g_lbl": gl, "g_paths": gp, "rank_idx": r_idx, "cls_map": c_map}

    # Fila de control: Detector Crop sin margen (margin=0.0)
    qe_m0, ql_m0, _, _, _ = extraer_embeddings_pipeline(df_q, enc, det, device, modo="detector_crop", margin=0.0)
    ge_m0, gl_m0, _, _, _ = extraer_embeddings_pipeline(df_g, enc, det, device, modo="detector_crop", margin=0.0)
    experimentos["detector_crop_m0"], _, _, _, aps_dict["detector_crop_m0"] = evaluar_retrieval(
        qe_m0, ql_m0, ge_m0, gl_m0, metrica="cosine", exclude_self=is_val
    )

    _, _, r_euc, _, _ = evaluar_retrieval(
        cache["detector_crop"]["q_emb"], cache["detector_crop"]["q_lbl"],
        cache["detector_crop"]["g_emb"], cache["detector_crop"]["g_lbl"],
        metrica="euclidean", exclude_self=is_val
    )
    assert np.array_equal(cache["detector_crop"]["rank_idx"][:, :10], r_euc[:, :10])

    soft_ckpt = "checkpoints/best_encoder_softmax.pt"
    has_soft = os.path.exists(soft_ckpt)
    if has_soft:
        enc_s = PetEncoderCNN(EMBEDDING_DIM).to(device)
        enc_s.load_state_dict(torch.load(soft_ckpt, map_location=device))
        enc_s.eval()
        qs, qls, _, _, _ = extraer_embeddings_pipeline(df_q, enc_s, det, device, modo="detector_crop", margin=margin)
        gs, gls, _, _, _ = extraer_embeddings_pipeline(df_g, enc_s, det, device, modo="detector_crop", margin=margin)
        experimentos["softmax_detector_crop"], _, _, _, aps_dict["softmax_detector_crop"] = evaluar_retrieval(
            qs, qls, gs, gls, metrica="cosine", exclude_self=is_val
        )

    tr_128, _, _, _, _ = extraer_embeddings_pipeline(df_train, enc, det, device, modo="detector_crop", margin=margin)
    pca_64 = PCA(n_components=64, random_state=SEED).fit(tr_128)
    q64 = pca_64.transform(cache["detector_crop"]["q_emb"])
    g64 = pca_64.transform(cache["detector_crop"]["g_emb"])
    q64 /= (np.linalg.norm(q64, axis=1, keepdims=True) + 1e-8)
    g64 /= (np.linalg.norm(g64, axis=1, keepdims=True) + 1e-8)
    experimentos["detector_crop_64d"], _, _, _, aps_dict["detector_crop_64d"] = evaluar_retrieval(
        q64, cache["detector_crop"]["q_lbl"], g64, cache["detector_crop"]["g_lbl"], metrica="cosine", exclude_self=is_val
    )

    q_ens = F.normalize(torch.tensor((1 - alpha) * cache["full_image"]["q_emb"] + alpha * cache["detector_crop"]["q_emb"]), p=2, dim=1).numpy()
    g_ens = F.normalize(torch.tensor((1 - alpha) * cache["full_image"]["g_emb"] + alpha * cache["detector_crop"]["g_emb"]), p=2, dim=1).numpy()
    m_ens, sim_ens, r_ens, cmap_ens, aps_dict["ensemble_full_crop"] = evaluar_retrieval(
        q_ens, cache["detector_crop"]["q_lbl"], g_ens, cache["detector_crop"]["g_lbl"], metrica="cosine", exclude_self=is_val
    )
    experimentos["ensemble_full_crop"] = m_ens
    cache["ensemble_full_crop"] = {
        **cache["detector_crop"], "q_emb": q_ens, "g_emb": g_ens, "rank_idx": r_ens, "cls_map": cmap_ens
    }

    orden = [
        ("random", "0. Baseline Ranking Aleatorio"),
        ("raw_pixels", "1. Baseline Píxeles Crudos Centrados (32x32, Coseno)"),
        ("hsv_hist", "2. Baseline Clásico Histograma HSV (512D, Coseno)"),
        ("full_image", "3. Encoder Coseno 128D (Imagen Completa)"),
        ("center_crop", f"4. Ablación Recorte Fijo Central (60%, margen {int(margin*100)}%)"),
        ("detector_crop_m0", "5. Control Detector Crop sin margen (0%) + Encoder 128D"),
        ("detector_crop", f"6. Detector Crop (margen {int(margin*100)}%) + Encoder 128D"),
    ]
    if has_soft:
        orden.append(("softmax_detector_crop", "7. Ablación Pérdida Softmax + Detector Crop"))
    orden.extend([
        ("detector_crop_64d", "8. Compresión Detector Crop + PCA 64D"),
        ("ensemble_full_crop", f"9. Fusión Global+Crop (alpha={alpha}) + Encoder 128D"),
    ])

    df_comp = pd.DataFrame([experimentos[k] for k, _ in orden], index=[lbl for _, lbl in orden])
    print(f"\n=== TABLA COMPARATIVA ({args.split.upper()}) ===")
    print(df_comp.round(4).to_string())
    df_comp.round(4).to_csv(f"resultados/tabla_comparativa_{args.split}.csv")

    print("\n=== BOOTSTRAP PAREADO DELTA mAP (IC 95%) ===")
    pares = [
        ("Detector Crop vs Recorte Fijo Central", "detector_crop", "center_crop"),
        ("Detector Crop vs Full Image", "detector_crop", "full_image"),
        ("Fusión vs Detector Crop", "ensemble_full_crop", "detector_crop"),
    ]
    if has_soft:
        pares.append(("Encoder Coseno vs Softmax (Detector Crop)", "detector_crop", "softmax_detector_crop"))
    for nombre, ka, kb in pares:
        dm, lo, hi = delta_map_ci(aps_dict[ka], aps_dict[kb])
        print(f"  {nombre:42s}: Delta mAP = {dm:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    df_ref = df_val if is_val else df_test_oficial
    ev_best = cache[cfg.get("mode", "ensemble_full_crop")]
    df_razas, rep_dict, _, _ = generar_reporte_razas(
        ev_best["q_lbl"], ev_best["g_lbl"], ev_best["rank_idx"], ev_best["cls_map"], df_ref, idx_to_class
    )
    df_razas.round(4).to_csv(f"resultados/metricas_37_razas_{args.split}.csv", index=False)
    print(f"\nMacro Avg (Votación Top-5) -> Precision: {rep_dict['macro avg']['precision']:.4f} | Recall: {rep_dict['macro avg']['recall']:.4f} | F1: {rep_dict['macro avg']['f1-score']:.4f}")

    if args.split == "test":
        np.savez_compressed(
            "checkpoints/gallery_index.npz",
            g_emb_full=cache["full_image"]["g_emb"],
            g_emb_crop=cache["detector_crop"]["g_emb"],
            g_emb_ens=cache["ensemble_full_crop"]["g_emb"],
            g_lbl=cache["detector_crop"]["g_lbl"],
            g_paths=np.array(cache["detector_crop"]["g_paths"]),
            class_names=np.array([idx_to_class[i] for i in range(N_CLASES)]),
            best_margin=np.array([margin]),
            best_alpha=np.array([alpha]),
            best_mode=np.array([cfg.get("mode", "ensemble_full_crop")])
        )
        print("Índice guardado en 'checkpoints/gallery_index.npz'")


if __name__ == "__main__":
    main()
