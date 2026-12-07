import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import PetEncoderCNN, PetClassifierCosine, PetClassifierSoftmax, PetDetectorOnEncoder
from data import (
    SEED, N_CLASES, EMBEDDING_DIM, BATCH_SIZE,
    seed_everything, seed_worker, get_transforms, preparar_dataframes, PetUnifiedDataset
)
from metrics import compute_iou


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento Encoder y Detector Oxford-IIIT Pet")
    parser.add_argument("--stage", type=str, required=True, choices=["encoder", "detector"])
    parser.add_argument("--loss", type=str, default="cosine", choices=["cosine", "softmax"])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    seed_everything(SEED)
    g_loader = torch.Generator()
    g_loader.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("checkpoints", exist_ok=True)

    df_train, df_val, _, _, _, _ = preparar_dataframes()
    train_tf, det_train_tf, eval_tf = get_transforms()

    if args.stage == "encoder":
        ld_tr = DataLoader(
            PetUnifiedDataset(df_train, train_tf), batch_size=args.batch_size,
            shuffle=True, num_workers=2, worker_init_fn=seed_worker, generator=g_loader
        )
        ld_va = DataLoader(PetUnifiedDataset(df_val, eval_tf), batch_size=args.batch_size, shuffle=False, num_workers=2)

        enc = PetEncoderCNN(EMBEDDING_DIM).to(device)
        if args.loss == "cosine":
            clf = PetClassifierCosine(enc, N_CLASES, EMBEDDING_DIM, scale=16.0).to(device)
            ckpt_out = "checkpoints/best_encoder.pt"
        else:
            clf = PetClassifierSoftmax(enc, N_CLASES, EMBEDDING_DIM).to(device)
            ckpt_out = "checkpoints/best_encoder_softmax.pt"

        opt = torch.optim.AdamW(clf.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.1)

        best_acc = 0.0
        for ep in range(1, args.epochs + 1):
            clf.train()
            for x, y, _, _ in ld_tr:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = crit(clf(x), y)
                loss.backward()
                opt.step()
            sched.step()

            clf.eval()
            c, t = 0, 0
            with torch.no_grad():
                for x, y, _, _ in ld_va:
                    x, y = x.to(device), y.to(device)
                    c += (clf(x).argmax(1) == y).sum().item()
                    t += y.size(0)
            acc = c / t
            if acc > best_acc:
                best_acc = acc
                torch.save(enc.state_dict(), ckpt_out)
            print(f"[Encoder-{args.loss}] Época {ep:02d}/{args.epochs} | Val Acc: {acc:.4f} (Best: {best_acc:.4f})")

    elif args.stage == "detector":
        ld_tr = DataLoader(
            PetUnifiedDataset(df_train, det_train_tf, require_box=True, is_det_train=True),
            batch_size=args.batch_size, shuffle=True, num_workers=2, worker_init_fn=seed_worker, generator=g_loader
        )
        ld_va = DataLoader(
            PetUnifiedDataset(df_val, eval_tf, require_box=True, is_det_train=False),
            batch_size=args.batch_size, shuffle=False, num_workers=2
        )

        enc = PetEncoderCNN(EMBEDDING_DIM).to(device)
        enc.load_state_dict(torch.load("checkpoints/best_encoder.pt", map_location=device))
        det = PetDetectorOnEncoder(enc, N_CLASES).to(device)
        opt = torch.optim.AdamW([p for p in det.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)

        best_iou = 0.0
        for ep in range(1, args.epochs + 1):
            det.train()
            for x, y, b, _ in ld_tr:
                x, y, b = x.to(device), y.to(device), b.to(device)
                opt.zero_grad()
                pb, pl = det(x)
                loss = 2.0 * F.smooth_l1_loss(pb, b) + 2.0 * (1.0 - compute_iou(pb, b)).mean() + 0.5 * F.cross_entropy(pl, y)
                loss.backward()
                opt.step()

            det.eval()
            ious = []
            with torch.no_grad():
                for x, _, b, _ in ld_va:
                    x, b = x.to(device), b.to(device)
                    pb, _ = det(x)
                    ious.extend(compute_iou(pb, b).cpu().numpy())
            miou = float(np.mean(ious))
            if miou > best_iou:
                best_iou = miou
                torch.save(det.state_dict(), "checkpoints/best_detector.pt")
            print(f"[Detector] Época {ep:02d}/{args.epochs} | Val Mean IoU: {miou:.4f} (Best: {best_iou:.4f})")


if __name__ == "__main__":
    main()
