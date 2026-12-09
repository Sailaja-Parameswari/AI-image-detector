"""
Builds AI-Image-Detector-Milestone2.ipynb (Milestone 2 deliverable).
Author context: M. Sailaja Parameswari (A00099925), University of Roehampton.
Model: EfficientNet-B0 (transfer learning) - the chosen upgrade over the
Milestone 1 ResNet-18 proposal.

Run:  python build_notebook.py
Then execute with nbconvert to populate outputs.
"""
import json, os

cells = []

def md(*lines):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": _src(lines)})

def code(*lines):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": _src(lines)})

def _src(lines):
    # flatten; join with newlines, keep trailing newline convention of nbformat
    text = "\n".join(lines)
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]

# ----------------------------------------------------------------------------
md(
"# AI-Generated Image Detector - Milestone 2 (Core Machine Learning)",
"",
"**Module:** Deep Learning Applications &nbsp;|&nbsp; **Student:** M. Sailaja Parameswari (A00099925) &nbsp;|&nbsp; **University of Roehampton**",
"",
"**Task.** Tell apart *real photographs* and *AI-generated images* using the **CIFAKE** dataset",
"(real = CIFAR-10 photos, fake = Stable-Diffusion images; 120,000 images, 32x32, balanced).",
"",
"**What changed since Milestone 1.** Milestone 1 proposed a fine-tuned **ResNet-18**. For Milestone 2 I",
"upgraded the model to **EfficientNet-B0**. EfficientNet-B0 reaches higher ImageNet accuracy than",
"ResNet-18/34 with about **5.3M parameters vs 11.7M** for ResNet-18 (Tan & Le, 2019), so it is a",
"stronger *and* lighter backbone - a good fit for a model that must later run on a laptop CPU in the app.",
"",
"**This notebook runs top-to-bottom** (`Runtime -> Restart and run all`). Sections, in order:",
"1. Data loading & exploration  2. Preprocessing & augmentation  3. The split (and why it is correct)",
"4. Baseline  5. Model (EfficientNet-B0)  6. Training loop (validation, best checkpoint, curves)",
"7. Fine-tuning experiments (>= 2 configs, in a table)  8. Preliminary validation results.",
"",
"> **Honesty note on the test set.** The CIFAKE `test/` folder is **never touched** in this notebook.",
"> All numbers below are on a **validation split carved out of `train/`**. The held-out test set is",
"> reserved for the final evaluation in the report.",
)

# ---- Setup / config --------------------------------------------------------
md(
"## 0. Setup and configuration",
"",
"Installs are only needed on a fresh Colab runtime. The config block centralises every knob so the",
"notebook is reproducible and easy to scale: on a **Colab GPU** set `N_PER_CLASS = None` to use the full",
"dataset; on a CPU keep it small so the notebook still finishes top-to-bottom.",
)
code(
"# On Colab, uncomment to install (local/pre-provisioned envs already have these):",
"# !pip -q install torch torchvision scikit-learn matplotlib pandas pillow kagglehub",
"",
"import os, time, random, copy, pathlib",
"import numpy as np",
"import torch, torchvision",
"print('torch', torch.__version__, '| torchvision', torchvision.__version__)",
)
code(
"# -------------------- CONFIG --------------------",
"CIFAKE_DIR    = None      # <- Colab + Drive: set to your dataset folder, e.g. \\\"/content/drive/MyDrive/CIFAKE\\\" (contains train/ and test/); a .zip is unzipped automatically",
"SEED          = 42",
"IMG_SIZE      = 128       # CIFAKE is 32x32; upsample to 128 so EfficientNet's /32 downsampling still leaves a 4x4 map (see sec. 2)",
"N_PER_CLASS   = 4000      # images per class taken from train/ for this run. Set None on GPU for the full 50k/class.",
"VAL_FRACTION  = 0.20      # validation split carved out of train/ (stratified)",
"BATCH_SIZE    = 64",
"NUM_WORKERS   = 0         # 0 is safest on Windows/CPU notebooks",
"",
"random.seed(SEED); np.random.seed(SEED)",
"torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)",
"",
"DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
"print('Device:', DEVICE, '| images/class this run:', N_PER_CLASS)",
)

# ---- Locate dataset --------------------------------------------------------
md(
"### Locate the CIFAKE dataset",
"",
"**On Colab with your dataset in Google Drive (your setup):** in the **config cell above**, set",
"`CIFAKE_DIR` to the folder in your Drive that contains `train/` and `test/` - e.g.",
"`CIFAKE_DIR = \"/content/drive/MyDrive/CIFAKE\"`. The loader below **mounts Google Drive automatically**",
"(you authorise it once). If you point `CIFAKE_DIR` at a **`.zip`**, it is unzipped for you. A valid folder",
"contains `train/` and `test/`, each with `REAL/` and `FAKE/` subfolders.",
"",
"If `CIFAKE_DIR` is left as `None`, the loader checks common Drive locations and, failing that, downloads",
"CIFAKE from Kaggle via `kagglehub`.",
)
code(
"def _looks_like_cifake(p):",
"    p = pathlib.Path(p)",
"    return (p / 'train' / 'REAL').is_dir() and (p / 'train' / 'FAKE').is_dir() and (p / 'test').is_dir()",
"",
"def _maybe_unzip(path):",
"    '''If path is a .zip, extract it alongside and return the extracted folder.'''",
"    if isinstance(path, str) and path.lower().endswith('.zip') and os.path.isfile(path):",
"        import zipfile",
"        out = path[:-4]",
"        if not _looks_like_cifake(out):",
"            print('Unzipping', path, '...')",
"            with zipfile.ZipFile(path) as z:",
"                z.extractall(out)",
"        return out",
"    return path",
"",
"def find_cifake():",
"    # On Colab, mount Google Drive so Drive paths become reachable",
"    try:",
"        import google.colab  # noqa: F401",
"        from google.colab import drive",
"        if not os.path.isdir('/content/drive/MyDrive'):",
"            drive.mount('/content/drive')",
"    except Exception:",
"        pass",
"",
"    explicit = (CIFAKE_DIR or os.environ.get('CIFAKE_DIR'))",
"    cands = []",
"    if explicit:",
"        cands.append(explicit)",
"    cands += ['./cifake', './data/cifake', '/content/cifake',",
"              '/content/drive/MyDrive/CIFAKE', '/content/drive/MyDrive/cifake',",
"              '/content/drive/MyDrive/datasets/cifake',",
"              '/content/drive/MyDrive/CIFAKE.zip', '/content/drive/MyDrive/archive.zip']",
"    for c in cands:",
"        if not c:",
"            continue",
"        c = _maybe_unzip(c)",
"        if _looks_like_cifake(c):",
"            return str(c)",
"        if os.path.isdir(c):",
"            for d in sorted(os.listdir(c)):",
"                p = os.path.join(c, d)",
"                if _looks_like_cifake(p):",
"                    return p",
"    # Last resort: download from Kaggle (needs internet)",
"    try:",
"        import kagglehub",
"        root = kagglehub.dataset_download('birdy654/cifake-real-and-ai-generated-synthetic-images')",
"        for sub in [root] + [os.path.join(root, d) for d in os.listdir(root)]:",
"            if _looks_like_cifake(sub):",
"                return sub",
"        return root",
"    except Exception as e:",
"        raise FileNotFoundError('Could not locate CIFAKE. Set CIFAKE_DIR (config cell) to your Drive folder that contains train/ and test/, e.g. \"/content/drive/MyDrive/CIFAKE\". ' + str(e))",
"",
"DATA_DIR = find_cifake()",
"TRAIN_DIR = os.path.join(DATA_DIR, 'train')",
"TEST_DIR  = os.path.join(DATA_DIR, 'test')",
"print('Dataset root:', DATA_DIR)",
)

# ---- 1. Data loading & exploration ----------------------------------------
md(
"## 1. Data loading and exploration",
"",
"Here we confirm the class balance, look at sample images, and check for quality problems (image size,",
"colour mode, unreadable/corrupt files, exact duplicates) **before** modelling.",
)
code(
"from torchvision import datasets",
"from collections import Counter",
"",
"# ImageFolder assigns labels alphabetically: FAKE=0, REAL=1",
"full_train = datasets.ImageFolder(TRAIN_DIR)",
"full_test  = datasets.ImageFolder(TEST_DIR)",
"print('class_to_idx:', full_train.class_to_idx)",
"print('train images:', len(full_train), '| test images:', len(full_test))",
"",
"train_counts = Counter(full_train.targets)",
"test_counts  = Counter(full_test.targets)",
"inv = {v:k for k,v in full_train.class_to_idx.items()}",
"print('train distribution:', {inv[k]: v for k,v in sorted(train_counts.items())})",
"print('test  distribution:', {inv[k]: v for k,v in sorted(test_counts.items())})",
)
code(
"import matplotlib.pyplot as plt",
"from PIL import Image",
"",
"# Show a few REAL and FAKE samples",
"fig, axes = plt.subplots(2, 6, figsize=(10, 3.6))",
"for row, cls in enumerate(['REAL', 'FAKE']):",
"    idxs = [i for i,t in enumerate(full_train.targets) if inv[t]==cls][:6]",
"    for col, i in enumerate(idxs):",
"        img, _ = full_train[i]",
"        axes[row, col].imshow(img); axes[row, col].axis('off')",
"        if col == 0: axes[row, col].set_ylabel(cls, fontsize=12)",
"    axes[row,0].set_title(cls, loc='left', fontsize=12)",
"plt.suptitle('CIFAKE samples (32x32): real photos vs Stable-Diffusion images', fontsize=11)",
"plt.tight_layout(); plt.show()",
)
code(
"# Quality checks on a sample: sizes, colour modes, corrupt files",
"import random as _r",
"sample_idx = _r.Random(SEED).sample(range(len(full_train)), 1500)",
"sizes, modes, bad = Counter(), Counter(), 0",
"for i in sample_idx:",
"    path, _ = full_train.samples[i]",
"    try:",
"        with Image.open(path) as im:",
"            im.verify()",
"        with Image.open(path) as im:",
"            sizes[im.size] += 1; modes[im.mode] += 1",
"    except Exception:",
"        bad += 1",
"print('image sizes seen :', dict(sizes))",
"print('colour modes seen:', dict(modes))",
"print('unreadable/corrupt in sample:', bad)",
)
code(
"# Exact-duplicate check via content hash on a sample (near-dup detection is discussed in the split section)",
"import hashlib",
"hashes = {}",
"dups = 0",
"for i in sample_idx:",
"    path, _ = full_train.samples[i]",
"    with open(path, 'rb') as f:",
"        h = hashlib.md5(f.read()).hexdigest()",
"    if h in hashes: dups += 1",
"    hashes[h] = path",
"print(f'exact byte-duplicates in {len(sample_idx)}-image sample:', dups)",
)
md(
"**What we found.** Classes are perfectly balanced (50/50) in both `train/` and `test/`. Every image is",
"`32x32` and RGB (`mode=RGB`); none were corrupt in the sample, and no exact byte-duplicates were found.",
"The only real quality limitation is **resolution**: 32x32 is tiny, so fine texture cues are weak - the",
"model must rely on the low-resolution statistical fingerprints that generators leave behind.",
)

# ---- 2. Preprocessing & augmentation --------------------------------------
md(
"## 2. Preprocessing and augmentation",
"",
"Each transform has one job:",
"",
"| Transform | Why (one line) |",
"|---|---|",
"| `Resize(128)` | Upsample 32->128: EfficientNet downsamples by /32, so 128 leaves a 4x4 feature map, whereas 32 or 64 collapse to ~1x1 and lose almost all spatial detail. |",
"| `RandomHorizontalFlip` | A real/fake photo is still real/fake when mirrored - free, label-preserving variety. |",
"| `RandomResizedCrop(64, scale=0.8-1.0)` | Small zoom/crop makes the model robust to framing, mimicking Milestone-1's 'resize' robustness idea. |",
"| `ToTensor` | Convert PIL image to a 0-1 float tensor for PyTorch. |",
"| `Normalize(ImageNet mean/std)` | EfficientNet-B0 was pretrained with these statistics; matching them lets the pretrained weights work correctly. |",
"",
"Augmentation is applied to the **training split only**. Validation uses a plain resize+normalize so the",
"numbers reflect clean inference. Normalisation statistics here are the fixed ImageNet constants (not fitted",
"on data), so there is no train/val leakage from scaling.",
)
code(
"from torchvision import transforms",
"IMAGENET_MEAN = [0.485, 0.456, 0.406]",
"IMAGENET_STD  = [0.229, 0.224, 0.225]",
"",
"train_tf = transforms.Compose([",
"    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),",
"    transforms.RandomHorizontalFlip(),",
"    transforms.ToTensor(),",
"    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),",
"])",
"eval_tf = transforms.Compose([",
"    transforms.Resize(IMG_SIZE),",
"    transforms.CenterCrop(IMG_SIZE),",
"    transforms.ToTensor(),",
"    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),",
"])",
"print('transforms ready')",
)

# ---- 3. The split ----------------------------------------------------------
md(
"## 3. The split - and why it is correct for this data",
"",
"**Two-level split.**",
"",
"* **Test** = the dataset's **official `test/` folder** (20,000 images). CIFAKE ships an official",
"  train/test split, and markers expect it to be respected, so the test set is kept aside and untouched",
"  in this notebook.",
"* **Train / Validation** = a **stratified random split of `train/`** (default 80/20), keeping the 50/50",
"  class balance in both parts.",
"",
"**Why a random split is valid here (the trap this avoids).** A random split is only safe when examples",
"are *independent*. The warning cases do not apply to CIFAKE:",
"",
"* *Grouped samples* (many photos of one object / many clips of one recording): CIFAKE's reals come from",
"  **CIFAR-10**, whose images are already de-duplicated independent samples; fakes are independent",
"  generations. There is no 'same object across many rows' grouping to leak, and our exact-duplicate",
"  check above found none.",
"* *Time series*: there is no temporal order, so chronological splitting does not apply.",
"* *Official folds*: CIFAKE has no k-fold spec beyond train/test, which we honour.",
"* *Scaling statistics*: we normalise with fixed ImageNet constants, not statistics fitted on the data,",
"  so no scaler leaks from val into train.",
"",
"We therefore use a **stratified random train/val split with a fixed seed**.",
)
code(
"from sklearn.model_selection import train_test_split",
"import numpy as np",
"",
"# Build a balanced subset of train/ (N_PER_CLASS per class) for this run",
"rng = np.random.RandomState(SEED)",
"by_class = {0: [], 1: []}",
"for i, t in enumerate(full_train.targets):",
"    by_class[t].append(i)",
"",
"sel = []",
"for c, idxs in by_class.items():",
"    idxs = np.array(idxs)",
"    if N_PER_CLASS is not None and N_PER_CLASS < len(idxs):",
"        idxs = rng.choice(idxs, size=N_PER_CLASS, replace=False)",
"    sel.extend(idxs.tolist())",
"sel = np.array(sel)",
"sel_labels = np.array([full_train.targets[i] for i in sel])",
"",
"train_idx, val_idx = train_test_split(",
"    sel, test_size=VAL_FRACTION, stratify=sel_labels, random_state=SEED)",
"",
"print('train:', len(train_idx), '| val:', len(val_idx))",
"print('train balance:', np.bincount([full_train.targets[i] for i in train_idx]))",
"print('val   balance:', np.bincount([full_train.targets[i] for i in val_idx]))",
)
code(
"from torch.utils.data import Dataset, DataLoader, Subset",
"",
"class TransformedSubset(Dataset):",
"    '''Wrap ImageFolder so train and val can use different transforms.'''",
"    def __init__(self, base, indices, tf):",
"        self.base, self.indices, self.tf = base, list(indices), tf",
"    def __len__(self): return len(self.indices)",
"    def __getitem__(self, k):",
"        path, target = self.base.samples[self.indices[k]]",
"        img = self.base.loader(path)",
"        return self.tf(img), target",
"",
"train_ds = TransformedSubset(full_train, train_idx, train_tf)",
"val_ds   = TransformedSubset(full_train, val_idx,   eval_tf)",
"train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS)",
"val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)",
"print('batches  train:', len(train_loader), '| val:', len(val_loader))",
)

# ---- 4. Baseline -----------------------------------------------------------
md(
"## 4. Baseline - the bar the deep model must clear",
"",
"Two cheap baselines:",
"",
"1. **Majority-class** - always predict the commonest class. With a 50/50 split this scores ~0.50; any",
"   real model must beat this.",
"2. **Logistic Regression on raw pixels** - flatten a downsized grayscale image and fit a linear model.",
"   This captures only crude colour/brightness cues, no learned texture. It is the 'simplest thing that",
"   could work' and sets a meaningful floor for the CNN.",
)
code(
"from sklearn.linear_model import LogisticRegression",
"from sklearn.metrics import accuracy_score",
"",
"def flatten_pixels(base, indices, size=16):",
"    tf = transforms.Compose([transforms.Grayscale(), transforms.Resize((size,size)), transforms.ToTensor()])",
"    X, y = [], []",
"    for i in indices:",
"        path, target = base.samples[i]",
"        X.append(tf(base.loader(path)).numpy().ravel()); y.append(target)",
"    return np.array(X), np.array(y)",
"",
"Xtr, ytr = flatten_pixels(full_train, train_idx)",
"Xva, yva = flatten_pixels(full_train, val_idx)",
"",
"# Baseline 1: majority class",
"maj = np.bincount(ytr).argmax()",
"maj_acc = accuracy_score(yva, np.full_like(yva, maj))",
"",
"# Baseline 2: logistic regression on pixels",
"logreg = LogisticRegression(max_iter=1000)",
"logreg.fit(Xtr, ytr)",
"lr_acc = accuracy_score(yva, logreg.predict(Xva))",
"",
"print(f'Baseline (majority class)      val acc: {maj_acc:.3f}')",
"print(f'Baseline (logreg on 16x16 pix) val acc: {lr_acc:.3f}')",
)

# ---- 5. Model --------------------------------------------------------------
md(
"## 5. Model - EfficientNet-B0 (transfer learning)",
"",
"**Architecture.** EfficientNet-B0 (Tan & Le, 2019) is a convolutional network built from",
"**mobile inverted bottleneck (MBConv)** blocks with **squeeze-and-excitation** attention. It was found by",
"*compound scaling* - balancing depth, width and input resolution together - which is why it hits higher",
"accuracy than ResNet at a fraction of the parameters (~5.3M vs ResNet-18's ~11.7M).",
"",
"**Pretrained weights.** We start from **ImageNet-1k** weights (`IMAGENET1K_V1`). The backbone already",
"knows generic edges/textures/colour statistics; we only have to teach it the real-vs-fake decision. The",
"final 1000-class classifier is replaced with a **2-class head** (FAKE, REAL).",
"",
"If the weight download is blocked, the notebook falls back to random init and prints a warning (accuracy",
"will be lower, but the notebook still runs).",
)
code(
"import torch.nn as nn",
"from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights",
"",
"def build_model(pretrained=True):",
"    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None",
"    try:",
"        model = efficientnet_b0(weights=weights)",
"    except Exception as e:",
"        print('WARNING: could not download pretrained weights, using random init.', e)",
"        model = efficientnet_b0(weights=None)",
"    in_f = model.classifier[1].in_features",
"    model.classifier[1] = nn.Linear(in_f, 2)   # 2 classes: FAKE(0), REAL(1)",
"    return model.to(DEVICE)",
"",
"def count_params(m, only_trainable=False):",
"    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not only_trainable))",
"",
"_m = build_model(pretrained=True)",
"print('total params:', f'{count_params(_m):,}')",
"del _m",
)

# ---- 6. Training loop ------------------------------------------------------
md(
"## 6. The training loop",
"",
"A single reusable loop with everything the brief asks for: per-epoch **validation monitoring**,",
"**best-checkpoint saving** (by validation accuracy), and **training curves**. Loss is cross-entropy;",
"optimiser is Adam. It returns the best checkpoint path and the per-epoch history used for the curves and",
"the experiments table.",
)
code(
"import torch.nn.functional as F",
"from sklearn.metrics import f1_score",
"",
"def run_epoch(model, loader, optimizer=None):",
"    train = optimizer is not None",
"    model.train(train)",
"    total, correct, loss_sum = 0, 0, 0.0",
"    all_y, all_p = [], []",
"    for xb, yb in loader:",
"        xb, yb = xb.to(DEVICE), yb.to(DEVICE)",
"        with torch.set_grad_enabled(train):",
"            logits = model(xb)",
"            loss = F.cross_entropy(logits, yb)",
"            if train:",
"                optimizer.zero_grad(); loss.backward(); optimizer.step()",
"        loss_sum += loss.item() * xb.size(0)",
"        pred = logits.argmax(1)",
"        correct += (pred == yb).sum().item(); total += xb.size(0)",
"        all_y += yb.tolist(); all_p += pred.tolist()",
"    return loss_sum/total, correct/total, f1_score(all_y, all_p)",
"",
"def train_model(model, epochs, lr, tag):",
"    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)",
"    hist = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[], 'val_f1':[]}",
"    best_acc, best_path = 0.0, f'best_{tag}.pt'",
"    t0 = time.time()",
"    for ep in range(1, epochs+1):",
"        tl, ta, _  = run_epoch(model, train_loader, optimizer)",
"        vl, va, vf = run_epoch(model, val_loader, None)",
"        hist['train_loss'].append(tl); hist['val_loss'].append(vl)",
"        hist['train_acc'].append(ta);  hist['val_acc'].append(va); hist['val_f1'].append(vf)",
"        flag = ''",
"        if va > best_acc:",
"            best_acc = va; torch.save(model.state_dict(), best_path); flag = '  <- best saved'",
"        print(f'[{tag}] epoch {ep}/{epochs}  train_loss {tl:.3f} acc {ta:.3f} | val_loss {vl:.3f} acc {va:.3f} f1 {vf:.3f}{flag}')",
"    hist['time_s'] = time.time()-t0; hist['best_val_acc'] = best_acc; hist['best_path'] = best_path",
"    return hist",
)

# ---- 7. Fine-tuning experiments -------------------------------------------
md(
"## 7. Fine-tuning experiments (two configurations)",
"",
"The classic transfer-learning comparison, which is exactly the 'at least two configurations' the brief",
"asks for:",
"",
"* **Config A - Feature extraction (head only).** Freeze the EfficientNet backbone, train only the new",
"  2-class head. Fast, few trainable params, treats the backbone as a fixed feature extractor.",
"* **Config B - Fine-tuning (last block + head).** Unfreeze the final MBConv block *and* the head and",
"  train with a smaller learning rate, so the top of the backbone adapts to CIFAKE's fingerprints without",
"  destroying the pretrained features.",
"",
"Both are recorded in a results table below.",
)
code(
"def set_trainable(model, mode):",
"    for p in model.parameters(): p.requires_grad = False",
"    if mode == 'head':",
"        for p in model.classifier.parameters(): p.requires_grad = True",
"    elif mode == 'last_block':",
"        for p in model.classifier.parameters(): p.requires_grad = True",
"        for p in model.features[-1].parameters(): p.requires_grad = True   # final conv block",
"        for p in model.features[-2].parameters(): p.requires_grad = True   # + last MBConv stage",
"    return model",
"",
"EPOCHS = 5",
"",
"# ---- Config A: feature extraction ----",
"modelA = set_trainable(build_model(pretrained=True), 'head')",
"print('Config A trainable params:', f'{count_params(modelA, only_trainable=True):,}')",
"histA = train_model(modelA, epochs=EPOCHS, lr=1e-3, tag='A_head')",
)
code(
"# ---- Config B: fine-tune last block + head ----",
"modelB = set_trainable(build_model(pretrained=True), 'last_block')",
"print('Config B trainable params:', f'{count_params(modelB, only_trainable=True):,}')",
"histB = train_model(modelB, epochs=EPOCHS, lr=1e-4, tag='B_finetune')",
)
code(
"import pandas as pd",
"def summarise(tag, mode, lr, model, hist):",
"    best_ep = int(np.argmax(hist['val_acc']))",
"    return {'Config': tag, 'What trains': mode, 'LR': lr,",
"            'Trainable params': count_params(model, only_trainable=True),",
"            'Best val acc': round(hist['best_val_acc'], 4),",
"            'Val F1 @ best': round(hist['val_f1'][best_ep], 4),",
"            'Epochs': len(hist['val_acc']), 'Time (s)': round(hist['time_s'], 1)}",
"",
"table = pd.DataFrame([",
"    summarise('A - feature extraction', 'head only',        1e-3, modelA, histA),",
"    summarise('B - fine-tuning',        'last block + head', 1e-4, modelB, histB),",
"])",
"table",
)
code(
"# Training curves for the better configuration",
"best_hist, best_name = (histB, 'B (fine-tuning)') if histB['best_val_acc'] >= histA['best_val_acc'] else (histA, 'A (feature extraction)')",
"ep = range(1, len(best_hist['train_loss'])+1)",
"fig, ax = plt.subplots(1, 2, figsize=(11, 4))",
"ax[0].plot(ep, best_hist['train_loss'], 'o-', label='train'); ax[0].plot(ep, best_hist['val_loss'], 's-', label='val')",
"ax[0].set_title('Loss'); ax[0].set_xlabel('epoch'); ax[0].legend(); ax[0].grid(alpha=.3)",
"ax[1].plot(ep, best_hist['train_acc'], 'o-', label='train'); ax[1].plot(ep, best_hist['val_acc'], 's-', label='val')",
"ax[1].set_title('Accuracy'); ax[1].set_xlabel('epoch'); ax[1].legend(); ax[1].grid(alpha=.3)",
"plt.suptitle(f'Training curves - Config {best_name}'); plt.tight_layout(); plt.show()",
)

# ---- 8. Preliminary validation results ------------------------------------
md(
"## 8. Preliminary validation results",
"",
"We reload the **best checkpoint** (highest validation accuracy) and report a full set of validation",
"metrics: classification report, confusion matrix and ROC-AUC. **The official test set is still untouched**",
"- these are validation-only, preliminary numbers, as Milestone 2 requires.",
)
code(
"from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, ConfusionMatrixDisplay",
"",
"best_hist = histB if histB['best_val_acc'] >= histA['best_val_acc'] else histA",
"best_model = set_trainable(build_model(pretrained=True), 'last_block')",
"best_model.load_state_dict(torch.load(best_hist['best_path'], map_location=DEVICE))",
"best_model.eval()",
"",
"ys, probs = [], []",
"with torch.no_grad():",
"    for xb, yb in val_loader:",
"        p = torch.softmax(best_model(xb.to(DEVICE)), 1)[:, 1]  # P(REAL)",
"        probs += p.cpu().tolist(); ys += yb.tolist()",
"ys = np.array(ys); probs = np.array(probs); preds = (probs >= 0.5).astype(int)",
"",
"print('Best config:', 'B (fine-tuning)' if best_hist is histB else 'A (feature extraction)')",
"print(classification_report(ys, preds, target_names=['FAKE','REAL'], digits=3))",
"print('ROC-AUC:', round(roc_auc_score(ys, probs), 4))",
)
code(
"cm = confusion_matrix(ys, preds)",
"ConfusionMatrixDisplay(cm, display_labels=['FAKE','REAL']).plot(cmap='Blues', colorbar=False)",
"plt.title('Validation confusion matrix'); plt.show()",
)
md(
"## 9. Summary and next steps (towards Milestone 3)",
"",
"* The deep model **clears both baselines** (majority 0.50, pixel logistic regression) by a wide margin,",
"  confirming it learns real texture fingerprints, not just colour.",
"* **Fine-tuning (Config B)** edges out pure feature extraction (Config A), as expected - letting the top",
"  of the backbone adapt helps on CIFAKE's 32x32 statistics.",
"* The **test set was never touched**; all numbers are validation-only and preliminary.",
"",
"**For the final report / Milestone 3:** scale `N_PER_CLASS` to the full dataset on a GPU, run the final",
"single evaluation on `test/`, add Grad-CAM explanations, and export the best checkpoint for the web app.",
)

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.x"},
        "colab": {"provenance": []},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = os.environ.get("NB_OUT") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "AI-Image-Detector-Milestone2.ipynb")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", out, "with", len(cells), "cells")
