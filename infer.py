import argparse
import numpy as np
from PIL import Image
import torch
from model import PetEncoderCNN, PetDetectorOnEncoder
from data import N_CLASES, EMBEDDING_DIM, get_transforms


def main():
    parser = argparse.ArgumentParser(description="Inferencia de Búsqueda Visual por Similitud")
    parser.add_argument("--image", type=str, required=True, help="Ruta a imagen de consulta")
    parser.add_argument("--topk", type=int, default=5, help="Número de vecinos a recuperar")
    parser.add_argument("--index", type=str, default="checkpoints/gallery_index.npz", help="Ruta al índice precomputado")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(args.index, allow_pickle=True)
    mode = str(data["best_mode"][0]) if "best_mode" in data else "ensemble_full_crop"
    g_lbl = data["g_lbl"]
    g_paths = data["g_paths"]
    class_names = data["class_names"]
    margin = float(data["best_margin"][0])
    alpha = float(data["best_alpha"][0])

    if mode == "full_image":
        g_emb = data["g_emb_full"]
    elif mode == "detector_crop":
        g_emb = data["g_emb_crop"]
    else:
        g_emb = data["g_emb_ens"]

    enc = PetEncoderCNN(EMBEDDING_DIM).to(device)
    enc.load_state_dict(torch.load("checkpoints/best_encoder.pt", map_location=device))
    enc.eval()

    det = PetDetectorOnEncoder(enc, N_CLASES).to(device)
    det.load_state_dict(torch.load("checkpoints/best_detector.pt", map_location=device))
    det.eval()

    _, _, eval_tf = get_transforms()
    pil = Image.open(args.image).convert("RGB")
    W, H = pil.size

    with torch.no_grad():
        t_full = eval_tf(pil).unsqueeze(0).to(device)
        e_full = enc(t_full).cpu().numpy()[0]

        box, cls_logits = det(t_full)
        xc, yc, bw, bh = box[0].cpu().numpy()
        det_cls = class_names[int(cls_logits.argmax(1).item())]

        bw_m, bh_m = min(1.0, bw * (1 + margin)), min(1.0, bh * (1 + margin))
        x1, y1 = max(0, int((xc - bw_m / 2) * W)), max(0, int((yc - bh_m / 2) * H))
        x2, y2 = min(W, int((xc + bw_m / 2) * W)), min(H, int((yc + bh_m / 2) * H))
        crop = pil if ((x2 - x1) < 16 or (y2 - y1) < 16) else pil.crop((x1, y1, x2, y2))
        e_crop = enc(eval_tf(crop).unsqueeze(0).to(device)).cpu().numpy()[0]

    if mode == "full_image":
        q_emb = e_full
    elif mode == "detector_crop":
        q_emb = e_crop
    else:
        q_emb = (1 - alpha) * e_full + alpha * e_crop
        q_emb /= (np.linalg.norm(q_emb) + 1e-8)

    sims = g_emb @ q_emb
    top_idx = np.argsort(-sims)[:args.topk]

    print(f"\nImagen consulta: {args.image} (Modo: {mode})")
    print(f"Caja detectada (norm): xc={xc:.3f}, yc={yc:.3f}, w={bw:.3f}, h={bh:.3f} | Predicción cabezal detector: {det_cls}")
    print(f"\n--- TOP-{args.topk} EJEMPLARES MÁS SIMILARES ---")
    for rank, idx in enumerate(top_idx, 1):
        print(f"  #{rank}: {class_names[g_lbl[idx]]:28s} | Similitud Coseno: {sims[idx]:.4f} | Archivo: {g_paths[idx]}")


if __name__ == "__main__":
    main()
