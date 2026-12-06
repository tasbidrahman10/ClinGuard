"""Paper check of a candidate finding spotter on the laptop CPU (decision I34; option (c1) of DECISIONS Q9).

  .venv-spot/Scripts/python.exe scripts/spotter_check.py --hf-repo tasbid66/clinguard-runs --encoder xrv:chex

Session 7 showed that the report writer follows the findings named in its prompt, and that a classifier on
Qwen2.5-VL's image features cannot name them reliably. This script tries other image encoders, none of them
trained on IU X-ray (OpenI), with exactly the classifier of session 7 (clinguard.model.classifier: logistic
regression per finding on the training studies, cut-offs on the calibration studies) and reports the
label-level check on the development studies: would a writer that copies the named findings beat the
always-normal and the constant report?

Encoders (separate environment .venv-spot: torchxrayvision, transformers; CPU):
  xrv:<w>    torchxrayvision, w = chex (CheXpert), mimic_ch / mimic_nb (MIMIC-CXR), nih (NIH), pc (PadChest)
             [DenseNet121, 224 px], or res512 (ResNet50, 512 px; PadChest, NIH, RSNA, SIIM, VinDr).
             Features: pooled last layer + the model's own outputs for the pathologies it was trained on.
             The "all" weights include OpenI and are refused.
  rad-dino   microsoft/rad-dino (MIMIC-CXR, CheXpert, NIH, PadChest, BRAX): CLS token + mean patch token.
Features of every training, calibration and development study are cached in runs_work/spotter/<name>/
(git-ignored; never committed). --direct adds the torchxrayvision model's own output as a score without any
training (cut-off still on calibration). --combine concatenates the cached features of several encoders.
--upload writes classifier/<name>/{predictions,report}.json to the private store.
--per-site (decision I36) fits the logistic regressions and cut-offs of each hospital on its own training and
calibration studies only and names findings for that hospital's own studies (name suffix _per_site); a
finding with a single class among a hospital's training studies is never named there.
--federated (decision I38) fits ONE shared set of heads by the federated protocol of
classifier.fit_classifiers_federated (each hospital computes only on its own studies and shares sums), checks
it against the pooled fit (simulation only), and also writes the heads themselves (name suffix _fed;
heads.safetensors: the standardization and each finding's weights; the cut-offs are in predictions.json).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

ROLES = ("train", "calibration", "development")
XRV_WEIGHTS = {"chex": "densenet121-res224-chex", "mimic_ch": "densenet121-res224-mimic_ch",
               "mimic_nb": "densenet121-res224-mimic_nb", "nih": "densenet121-res224-nih",
               "pc": "densenet121-res224-pc", "res512": "resnet50-res512-all"}
# our finding -> torchxrayvision output used by --direct (the largest of several)
XRV_DIRECT = {"Enlarged Cardiomediastinum": ["Enlarged Cardiomediastinum"], "Cardiomegaly": ["Cardiomegaly"],
              "Lung Opacity": ["Lung Opacity"], "Lung Lesion": ["Lung Lesion", "Nodule", "Mass"],
              "Atelectasis": ["Atelectasis"], "Pleural Effusion": ["Effusion"], "Fracture": ["Fracture"]}
L2_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def _square_resize(t, res):
    """Centre crop to a square, then bilinear (antialiased) resize to res x res. t: [C, H, W]."""
    import torch.nn.functional as F
    _, h, w = t.shape
    s = min(h, w)
    t = t[:, (h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    return F.interpolate(t[None], size=(res, res), mode="bilinear", antialias=True, align_corners=False)[0]


def xrv_encoder(key):
    import numpy as np
    import torch
    import torchxrayvision as xrv
    from PIL import Image
    if key not in XRV_WEIGHTS:
        raise SystemExit(f"unknown torchxrayvision weights '{key}' (the 'all' DenseNet includes OpenI = IU X-ray)")
    weights = XRV_WEIGHTS[key]
    model = xrv.models.ResNet(weights=weights) if weights.startswith("resnet") else xrv.models.DenseNet(weights=weights)
    model.eval()
    res = 512 if weights.startswith("resnet") else 224
    keep = [i for i, n in enumerate(model.pathologies) if n]

    def encode(paths):
        imgs = []
        for p in paths:
            a = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
            a = xrv.datasets.normalize(a, 255)                       # [-1024, 1024]
            imgs.append(_square_resize(torch.from_numpy(a)[None], res))
        x = torch.stack(imgs)
        with torch.no_grad():
            if weights.startswith("resnet"):
                feats = model.features(x)
                logits = model.model.fc(feats)
            else:
                feats = model.features2(x)
                logits = model.classifier(feats)
        return feats, logits[:, keep]
    return encode, [model.pathologies[i] for i in keep], dict(weights=weights, resolution=res)


def rad_dino_encoder():
    import torch
    from huggingface_hub import HfApi
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    rev = HfApi().model_info("microsoft/rad-dino").sha
    proc = AutoImageProcessor.from_pretrained("microsoft/rad-dino", revision=rev)
    model = AutoModel.from_pretrained("microsoft/rad-dino", revision=rev).eval()

    def encode(paths):
        images = [Image.open(p).convert("RGB") for p in paths]
        with torch.no_grad():
            h = model(**proc(images=images, return_tensors="pt")).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=1), None
    return encode, [], dict(model="microsoft/rad-dino", revision=rev)


def cached_features(name, examples, work_dir, batch):
    """{role: (uids, features, outputs or None)}, output names, info; computed once and cached."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    path = os.path.join(work_dir, "spotter", name, "features.safetensors")
    if not os.path.exists(path):
        if name.startswith("xrv-"):
            encode, out_names, info = xrv_encoder(name.split("-", 1)[1])
        elif name == "rad-dino":
            encode, out_names, info = rad_dino_encoder()
        else:
            raise SystemExit(f"unknown encoder '{name}'")
        torch.set_num_threads(os.cpu_count() or 4)
        tensors, meta = {}, dict(output_names=json.dumps(out_names), info=json.dumps(info))
        for role in ROLES:
            feats, outs = [], []
            ex = examples[role]
            for i in range(0, len(ex), batch):
                f, o = encode([e.image_path for e in ex[i:i + batch]])
                feats.append(f.float())
                if o is not None:
                    outs.append(o.float())
                print(f"  {name} {role}: {min(i + batch, len(ex))}/{len(ex)}", end="\r", flush=True)
            print()
            tensors[f"{role}/features"] = torch.cat(feats).contiguous()
            if outs:
                tensors[f"{role}/outputs"] = torch.cat(outs).contiguous()
            meta[role] = json.dumps([e.uid for e in ex])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        save_file(tensors, path, metadata=meta)
    out = {}
    with safe_open(path, "pt") as f:
        meta = f.metadata()
        for role in ROLES:
            uids = json.loads(meta[role])
            if uids != [e.uid for e in examples[role]]:
                raise SystemExit(f"{path} holds other studies; delete it to recompute")
            outs = f.get_tensor(f"{role}/outputs") if f"{role}/outputs" in f.keys() else None
            out[role] = (uids, f.get_tensor(f"{role}/features"), outs)
    return out, json.loads(meta["output_names"]), json.loads(meta["info"])


def direct_report(cache, out_names, labels, dev_labels):
    """The encoder's own outputs as scores (no training), cut-offs on calibration."""
    from clinguard.model import classifier
    rows, pred = {}, {r: {} for r in ("calibration", "development")}
    for finding, sources in XRV_DIRECT.items():
        idx = [out_names.index(s) for s in sources if s in out_names]
        if not idx:
            continue
        score = {r: cache[r][2][:, idx].max(1).values.tolist() for r in ("calibration", "development")}
        ci, cy = classifier._rows(cache["calibration"][0], None, labels["calibration"], finding)
        cut = classifier.choose_cutoff([score["calibration"][i] for i in ci], cy.tolist())
        row = dict(train_positive=0, calib_auroc=classifier.auroc([score["calibration"][i] for i in ci], cy.tolist()), **cut)
        di, dy = classifier._rows(cache["development"][0], None, dev_labels, finding)
        ds = [score["development"][i] for i in di]
        flags = [cut["cutoff"] is not None and v >= cut["cutoff"] for v in ds]
        row.update(dev_auroc=classifier.auroc(ds, dy.tolist()),
                   dev_correct=sum(bool(f and t) for f, t in zip(flags, dy.tolist())),
                   dev_wrong=sum(bool(f and not t) for f, t in zip(flags, dy.tolist())))
        rows[finding] = row
        for r in pred:
            for k, u in enumerate(cache[r][0]):
                if cut["cutoff"] is not None and score[r][k] >= cut["cutoff"]:
                    pred[r].setdefault(u, []).append(finding)
    for r in pred:
        pred[r] = {u: pred[r].get(u, []) for u in cache[r][0]}
    return rows, pred


def label_check(dev_pred, dev_labels):
    from clinguard.eval import metrics
    order = list(dev_pred)
    k = len(order) // 2
    shuffled = {u: dev_pred[order[(i + k) % len(order)]] for i, u in enumerate(order)}
    return dict(predicted=metrics.label_level_check(dev_pred, dev_labels),
                shuffled=metrics.label_level_check(shuffled, dev_labels),
                constant_report=list(metrics.CONSTANT_REPORT_V1))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", nargs="+", required=True,
                   help="xrv:<chex|mimic_ch|mimic_nb|nih|pc|res512> or rad-dino; several = features concatenated")
    p.add_argument("--hf-repo", required=True)
    p.add_argument("--inputs", choices=("features", "outputs", "both"), default="both",
                   help="what the logistic regression sees for torchxrayvision encoders")
    p.add_argument("--direct", action="store_true", help="also the torchxrayvision outputs as scores, no training")
    p.add_argument("--upload", action="store_true", help="write classifier/<name>/ to the store")
    p.add_argument("--per-site", action="store_true", help="each hospital's own heads for its own studies (I36)")
    p.add_argument("--federated", action="store_true", help="one shared set of heads, fitted federatedly (I38)")
    p.add_argument("--partition", default="skew_v1")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--work-dir", default="runs_work")
    p.add_argument("--raw-dir", default="data/raw/iu_xray")
    p.add_argument("--images-dir", default="data/raw/iu_xray/images/images_normalized")
    p.add_argument("--manifest-dir", default="manifests")
    a = p.parse_args(argv)

    import torch
    import classify
    from clinguard.data import dataset
    from clinguard.model import classifier
    from clinguard.utils.hf_sync import HFStore
    store = HFStore(a.hf_repo)
    m = dataset.verify_source(a.raw_dir, a.manifest_dir, a.partition)
    by_site = {s: {r: dataset.load_examples(a.raw_dir, a.images_dir, a.manifest_dir, a.partition, s, r) for r in ROLES}
               for s in m["sites"]}
    examples = {r: [e for s in m["sites"] for e in by_site[s][r]] for r in ROLES}
    site_of = {e.uid: s for s in m["sites"] for r in ROLES for e in by_site[s][r]}
    labels = {"train": json.loads(store.read_bytes("labels/chexbert_train.json")),
              "calibration": json.loads(store.read_bytes("labels/chexbert_calibration.json"))}
    dev_labels = json.loads(store.read_bytes("diagnostics/dev_ref_labels_chexbert.json"))

    parts, infos, caches = {r: [] for r in ROLES}, {}, {}
    for enc in a.encoder:
        name = enc.replace(":", "-")
        cache, out_names, info = cached_features(name, examples, a.work_dir, a.batch)
        caches[name], infos[name] = (cache, out_names), info
        for r in ROLES:
            _, feats, outs = cache[r]
            use = [feats] if a.inputs in ("features", "both") or outs is None else []
            if outs is not None and a.inputs in ("outputs", "both"):
                use.append(outs)
            parts[r].append(torch.cat(use, dim=1))
    uids = {r: [e.uid for e in examples[r]] for r in ROLES}
    x = {r: torch.cat(parts[r], dim=1) for r in ROLES}
    name = "+".join(e.replace(":", "-") for e in a.encoder) + ("" if a.inputs == "both" else f"_{a.inputs}")
    if a.per_site:
        return per_site(a, store, name, infos, m["sites"], site_of, uids, x, labels, dev_labels)
    if a.federated:
        return federated(a, store, name, infos, m["sites"], site_of, uids, x, labels, dev_labels)
    clf = classifier.fit_classifiers((uids["train"], x["train"], labels["train"]),
                                     (uids["calibration"], x["calibration"], labels["calibration"]), l2_grid=L2_GRID)
    pred = {r: classifier.predict(clf, uids[r], x[r]) for r in ("calibration", "development")}
    report = dict(name=name, encoders=infos, inputs=a.inputs, n={r: len(uids[r]) for r in ROLES},
                  n_features=x["train"].shape[1], l2_grid=list(L2_GRID),
                  findings=classifier.summary(clf, (uids["development"], x["development"], dev_labels)),
                  label_level_check=label_check(pred["development"], dev_labels))
    classify.print_report(report)
    print("  chosen L2:", ", ".join(f"{f} {r['l2']:g}" for f, r in report["findings"].items()))

    if a.direct and len(a.encoder) == 1 and caches[a.encoder[0].replace(":", "-")][0]["train"][2] is not None:
        cache, out_names = caches[a.encoder[0].replace(":", "-")]
        rows, dpred = direct_report(cache, out_names, labels, dev_labels)
        direct = dict(name=f"{name} (own outputs, no training)", n=report["n"], findings=rows,
                      label_level_check=label_check(dpred["development"], dev_labels))
        classify.print_report(direct)
        report["direct"] = direct

    out_dir = os.path.join(a.work_dir, "spotter", name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    predictions = dict(name=name, encoders=infos, inputs=a.inputs, findings=list(clf["models"]),
                       cutoffs={f: mod["cutoff"] for f, mod in clf["models"].items()},
                       calibration=pred["calibration"], development=pred["development"])
    local = os.path.join(out_dir, "predictions.json")                 # local, git-ignored
    with open(local, "w") as f:
        json.dump(predictions, f, indent=1)
    if a.upload:
        store.upload_files({f"classifier/{name}/predictions.json": local,
                            f"classifier/{name}/report.json": os.path.join(out_dir, "report.json")},
                           f"classifier {name}: predictions and report")
        print(f"uploaded classifier/{name}/")
    return report


def per_site(a, store, name, infos, sites, site_of, uids, x, labels, dev_labels):
    """Decision I36: each hospital fits its own heads (training studies) and cut-offs (calibration studies) and
    names findings only for its own studies."""
    import classify
    from clinguard.data.dataset import HINT_WORDS
    from clinguard.model import classifier
    name = f"{name}_per_site"

    def part(role, site):
        idx = [i for i, u in enumerate(uids[role]) if site_of[u] == site]
        return [uids[role][i] for i in idx], x[role][idx]

    pred = {r: {} for r in ("calibration", "development")}
    sites_report, cutoffs = {}, {}
    for site in sites:
        clf = dict(models={})
        for finding in HINT_WORDS:
            try:
                c = classifier.fit_classifiers((*part("train", site), labels["train"]),
                                               (*part("calibration", site), labels["calibration"]),
                                               findings=(finding,), l2_grid=L2_GRID)
            except ValueError as e:                  # one class at this hospital: never named here
                print(f"  site {site}: {e}")
                continue
            clf["mean"], clf["std"] = c["mean"], c["std"]
            clf["models"].update(c["models"])
        for r in pred:
            pred[r].update(classifier.predict(clf, *part(r, site)))
        du, dx = part("development", site)
        sites_report[site] = dict(name=f"{name}, site {site}", n={r: len(part(r, site)[0]) for r in ROLES},
                                  findings=classifier.summary(clf, (du, dx, dev_labels)))
        cutoffs[site] = {f: mod["cutoff"] for f, mod in clf["models"].items()}
        classify.print_report(sites_report[site])
    pred = {r: {u: pred[r][u] for u in uids[r]} for r in pred}           # the order of the studies
    report = dict(name=name, encoders=infos, inputs=a.inputs, n={r: len(uids[r]) for r in ROLES},
                  l2_grid=list(L2_GRID), sites=sites_report, findings={},
                  label_level_check=label_check(pred["development"], dev_labels))
    chk = report["label_level_check"]
    for kind in ("predicted", "shuffled"):
        g = chk[kind]["v2"]["vs_always_normal"]
        print(f"{name} {kind}: named in {chk[kind]['studies_with_a_hint']} development studies | symmetric scoring "
              f"{g['baseline_only_errors']} fixed / {g['model_only_errors']} broken vs always-normal, "
              f"p = {g['p_one_sided']:.3g}")
    out_dir = os.path.join(a.work_dir, "spotter", name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    predictions = dict(name=name, encoders=infos, inputs=a.inputs, findings=list(HINT_WORDS), cutoffs=cutoffs,
                       calibration=pred["calibration"], development=pred["development"])
    local = os.path.join(out_dir, "predictions.json")
    with open(local, "w") as f:
        json.dump(predictions, f, indent=1)
    if a.upload:
        store.upload_files({f"classifier/{name}/predictions.json": local,
                            f"classifier/{name}/report.json": os.path.join(out_dir, "report.json")},
                           f"classifier {name}: predictions and report")
        print(f"uploaded classifier/{name}/")
    return report


def federated(a, store, name, infos, sites, site_of, uids, x, labels, dev_labels):
    """Decision I38: one shared set of heads by the federated fit; the pooled fit is computed only to check that
    the two agree. Writes predictions.json (with the cut-offs and the heads' SHA-256), report.json and
    heads.safetensors."""
    import classify
    import torch
    from safetensors.torch import save_file
    from clinguard.model import classifier
    from clinguard.utils.hashing import sha256_file
    name = f"{name}_fed"

    def part(role, site):
        idx = [i for i, u in enumerate(uids[role]) if site_of[u] == site]
        return [uids[role][i] for i in idx], x[role][idx]

    lab = {"train": labels["train"], "calibration": labels["calibration"]}
    split = {r: {s: (*part(r, s), lab[r]) for s in sites} for r in lab}
    fed = classifier.fit_classifiers_federated(split["train"], split["calibration"], l2_grid=L2_GRID)
    pooled = classifier.fit_classifiers((uids["train"], x["train"], labels["train"]),
                                        (uids["calibration"], x["calibration"], labels["calibration"]),
                                        l2_grid=L2_GRID)
    pred = {r: classifier.predict(fed, uids[r], x[r]) for r in ROLES}
    pooled_pred = {r: classifier.predict(pooled, uids[r], x[r]) for r in ROLES}
    fm, pm = fed["models"], pooled["models"]
    same_cutoffs = all((fm[f]["cutoff"] is None) == (pm[f]["cutoff"] is None)
                       and (fm[f]["cutoff"] is None or abs(fm[f]["cutoff"] - pm[f]["cutoff"]) < 1e-6) for f in fm)
    equivalence = dict(
        max_abs_weight_diff=max(float((fm[f]["w"] - pm[f]["w"]).abs().max()) for f in fm),
        max_abs_bias_diff=max(abs(float(fm[f]["b"] - pm[f]["b"])) for f in fm),
        max_abs_cutoff_diff=max((abs(fm[f]["cutoff"] - pm[f]["cutoff"]) for f in fm
                                 if fm[f]["cutoff"] is not None and pm[f]["cutoff"] is not None), default=0.0),
        same_l2=all(fm[f]["l2"] == pm[f]["l2"] for f in fm), same_cutoffs_named=same_cutoffs,
        same_predictions={r: pred[r] == pooled_pred[r] for r in ROLES},
        max_abs_std_diff=float((fed["std"] - (x["train"].double().std(0) + 1e-6)).abs().max()))
    print("federated vs pooled fit:", json.dumps(equivalence))

    out_dir = os.path.join(a.work_dir, "spotter", name)
    os.makedirs(out_dir, exist_ok=True)
    heads = os.path.join(out_dir, "heads.safetensors")
    tensors = {"mean": fed["mean"], "std": fed["std"]}
    for f, mod in fm.items():
        tensors[f"w/{f}"], tensors[f"b/{f}"] = mod["w"], mod["b"].reshape(1)
    save_file({k: v.contiguous() for k, v in tensors.items()}, heads)          # no metadata: byte-stable
    report = dict(name=name, encoders=infos, inputs=a.inputs, n={r: len(uids[r]) for r in ROLES},
                  n_features=x["train"].shape[1], l2_grid=list(L2_GRID), sites=list(sites),
                  protocol="federated fit, decision I38 (clinguard.model.classifier.fit_classifiers_federated)",
                  equivalence_with_pooled_fit=equivalence,
                  findings=classifier.summary(fed, (uids["development"], x["development"], dev_labels)),
                  label_level_check=label_check(pred["development"], dev_labels))
    classify.print_report(report)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    predictions = dict(name=name, encoders=infos, inputs=a.inputs, findings=list(fm),
                       cutoffs={f: mod["cutoff"] for f, mod in fm.items()}, heads_sha256=sha256_file(heads),
                       calibration=pred["calibration"], development=pred["development"])
    local = os.path.join(out_dir, "predictions.json")
    with open(local, "w") as f:
        json.dump(predictions, f, indent=1)
    print(f"predictions.json SHA-256 {sha256_file(local)}; heads.safetensors SHA-256 {predictions['heads_sha256']}")
    if a.upload:
        store.upload_files({f"classifier/{name}/predictions.json": local,
                            f"classifier/{name}/report.json": os.path.join(out_dir, "report.json"),
                            f"classifier/{name}/heads.safetensors": heads},
                           f"classifier {name}: federated heads (I38), predictions and report")
        print(f"uploaded classifier/{name}/")
    return report


if __name__ == "__main__":
    main()
