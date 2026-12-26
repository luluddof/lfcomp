"""Correction de l'analyse en unites de latent (pas en unites d'image), par niveau. CPU."""
from outil import *
cfg, th = C.load_prior(1); net = C.load_analysis(1, cfg, "cpu"); A = []
for i in range(8):
    x = torch.from_numpy(image(f"t{i:02d}")).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad(): ys = net(x, torch.tensor([0]))
    py = [p / (M.step(1e-3) * 2. ** -k) for k, p in enumerate(M.pyramid(x, cfg))]
    A.append([[float((a - b).abs().mean()), float(b.square().mean().sqrt()), float((torch.round(a) != torch.round(b)).float().mean())] for a, b in zip(ys, py)])
A = np.mean(A, 0)
for k in range(7): print(k, "correction moyenne %.3f  rms pyramide %.2f  symboles changes %.1f %%" % (A[k, 0], A[k, 1], 100 * A[k, 2]))
print({k: "%.1e" % float(v.abs().mean()) for k, v in net.named_parameters() if k.startswith("out") and "weight" in k})
