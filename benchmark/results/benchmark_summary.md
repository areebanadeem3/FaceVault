# FaceVault Ablation & Classification Benchmark

Dataset: **200 photos** (100 solo + 100 group, 10 identities).

## Combined Metrics & Junk Folder Reduction

| Pipeline Stage | Faces | Folders (True=10) | Junk Folders | Impure | Unsorted Faces | MNL Blocks | Precision | Recall | F1 | Exact Match |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Before DIP (Pretrained Only · Raw BBox) | 312 | 53 | **43** | 0 | 0 | 0 | 0.9963 | 0.8686 | **0.9281** | 169/200 |
| + Umeyama 5-Point SVD Alignment | 312 | 12 | **2** | 0 | 0 | 0 | 1.0000 | 0.9968 | **0.9984** | 199/200 |
| + Adaptive Low-Light (YCrCb Gamma+CLAHE) | 313 | 13 | **3** | 0 | 0 | 0 | 1.0000 | 0.9968 | **0.9984** | 199/200 |
| + Flip TTA | 313 | 13 | **3** | 0 | 0 | 0 | 1.0000 | 0.9968 | **0.9984** | 199/200 |
| + Two-Pass Quality Gate | 313 | 10 | **0** | 0 | 2 | 0 | 1.0000 | 0.9968 | **0.9984** | 199/200 |
| + Must-Not-Link (Full Pipeline) | 313 | 10 | **0** | 0 | 2 | 0 | 1.0000 | 0.9968 | **0.9984** | 199/200 |

## Solo vs. Non-Solo Breakdown (Before DIP vs. After All DIP Filters)

| Stage | Solo B-Cubed F1 | Solo Exact | Group Precision | Group Recall | Group F1 | Group Exact |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Before DIP (Pretrained Only · Raw BBox) | 0.8864 | 100/100 | 0.9942 | 0.8066 | 0.8906 | 69/100 |
| + Must-Not-Link (Full Pipeline) | 0.9909 | 99/100 | 1.0000 | 1.0000 | 1.0000 | 100/100 |

## Zero-Duplication Pointer Storage

- **Originals stored once:** `6.17 MB` (200 files)
- **Equivalent copied storage:** `11.17 MB` (312 pointers across 10 folders)
- **Storage saved:** **`5.00 MB` (44.8%)**
- **Pointer integrity:** `0` broken links · Zero-copy verified: `True`
