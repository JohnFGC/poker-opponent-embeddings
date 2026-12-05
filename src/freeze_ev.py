"""Freeze the milestone's validation set (EV) and old 2016 sequences to disk, WITHOUT changing the pipeline.

Run from the directory you ran milestone_pipeline.py from (it needs raw2016.pkl there):
    python src/freeze_ev.py [milestone/milestone_pipeline.py]
Writes ev_2016.pt (EV tensors + bot/team of each sample + split bookkeeping) and old_seqs_2016.pkl
(the milestone `seqs`, for `stage_a_loader.py check`). It executes the pipeline only up to `class Net(`.
"""
import os, pickle, sys
import torch

path = sys.argv[1] if len(sys.argv) > 1 else "milestone/milestone_pipeline.py"
src = open(path).read()
g = {"__name__": "freeze_ev"}
exec(compile(src[:src.index("class Net(")], path, "exec"), g)      # download/parse/split/EV/REF only

EV, bot_id, train, val, seqs = g["EV"], g["bot_id"], g["train"], g["val"], g["seqs"]
assert set(g["val_teams"]) == {"hitcz", "hugh", "nyx"}, g["val_teams"]
inv = {i: b for b, i in bot_id.items()}
bots = [inv[i] for i in EV[3]]
out = dict(hist=EV[0].cpu(), state=EV[1].cpu(), y=EV[2].cpu(), bots=bots, teams=[g["team"](b) for b in bots],
           val_teams=sorted(g["val_teams"]), train_bots=sorted({s["bot"] for s in train}),
           val_bots=sorted({s["bot"] for s in val}), n_act=g["N_ACT"], ref_nll=g["REF"],
           n_train_seqs=len(train), n_val_seqs=len(val))
torch.save(out, "ev_2016.pt")
pickle.dump([dict(bot=s["bot"], team=s["team"], match=s["match"], R=s["R"]) for s in seqs],
            open("old_seqs_2016.pkl", "wb"))
print("EV hist/state/y:", tuple(out["hist"].shape), tuple(out["state"].shape), tuple(out["y"].shape))
print("val teams:", out["val_teams"], "| train bots:", len(out["train_bots"]), "| class-freq NLL:", round(out["ref_nll"], 4))
print("EV decisions per team:", {t: out["teams"].count(t) for t in sorted(set(out["teams"]))})
print("saved ev_2016.pt and old_seqs_2016.pkl")
