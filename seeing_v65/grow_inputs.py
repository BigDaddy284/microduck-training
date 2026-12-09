"""Add N new inputs (zero weights) at the END of the actor and critic inputs of an rsl_rl 5 checkpoint, so a 61-input
walk brain can be resumed as a 77-input seeing brain and behaves exactly the same at the start.
Usage: python grow_inputs.py <in.pt> <out.pt> [N=16] [mean=1.0] [std=0.6]"""
import sys, torch
src, dst = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
mean = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
std = float(sys.argv[5]) if len(sys.argv) > 5 else 0.6
ck = torch.load(src, map_location="cpu", weights_only=False)
for part in ("actor_state_dict", "critic_state_dict"):
    sd = ck[part]
    mkey = [k for k in sd if k.endswith("obs_normalizer._mean")]
    D = sd[mkey[0]].shape[-1] if mkey else None
    first = [k for k in sd if k.endswith("weight") and sd[k].dim() == 2 and (D is None or sd[k].shape[1] == D)]
    first = sorted(first, key=lambda k: list(sd.keys()).index(k))[0]
    D = sd[first].shape[1]
    W = sd[first]; sd[first] = torch.cat([W, torch.zeros(W.shape[0], n, dtype=W.dtype)], dim=1)
    for suf, val in (("_mean", mean), ("_var", std * std), ("_std", std)):
        for k in [k for k in sd if k.endswith("obs_normalizer." + suf)]:
            t = sd[k]; sd[k] = torch.cat([t, torch.full((*t.shape[:-1], n), val, dtype=t.dtype)], dim=-1)
    print(f"{part}: {first} {tuple(W.shape)} -> {tuple(sd[first].shape)}; normalizer {D} -> {D + n}")
if "optimizer_state_dict" in ck:
    ck["optimizer_state_dict"]["state"] = {}
    print("optimizer moments cleared (shapes changed)")
torch.save(ck, dst); print("saved", dst)
