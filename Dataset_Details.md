# Dataset: sx-mathoverflow (SNAP Stanford)

## 🔗 Dataset Link

# [https://snap.stanford.edu/data/sx-mathoverflow.html](https://snap.stanford.edu/data/sx-mathoverflow.html)

---

## Overview
The **sx-mathoverflow** dataset is a temporal interaction network from the [Stanford Network Analysis Platform (SNAP)](https://snap.stanford.edu/data/). It captures all user interactions on the [Math Overflow](https://mathoverflow.net/) Stack Exchange platform from **September 2009 to March 2016**.

Each edge represents a directed interaction between two users at a specific point in time, making this a rich temporal graph dataset suitable for dynamic influence analysis.

---

## Dataset Statistics

| Property | Value |
|---|---|
| Total Nodes (Users) | 24,818 |
| Total Temporal Edges | 506,550 |
| Edges in Static Graph | 239,978 |
| Time Span | 2,350 days |
| Monthly Snapshots | 79 |
| Time Period | Sep 2009 – Mar 2016 |

---

## Edge Types

The dataset contains three semantically distinct interaction types, each provided as a separate file:

| File | Edge Type | Count | Description |
|---|---|---|---|
| `sx-mathoverflow-a2q.txt` | Answer → Question | 107,581 | User u answered user v's question |
| `sx-mathoverflow-c2q.txt` | Comment → Question | 203,639 | User u commented on user v's question |
| `sx-mathoverflow-c2a.txt` | Comment → Answer | 195,330 | User u commented on user v's answer |
| `sx-mathoverflow.txt` | Union (all types) | 506,550 | All interactions combined |

---

## Data Format

Each line in the files follows this format:

```
SRC DST UNIXTS
```

- `SRC` — Source user ID (OwnerUserId from Stack Exchange)
- `DST` — Target user ID
- `UNIXTS` — Unix timestamp in seconds since epoch
- Lines starting with `#` are comments and should be skipped

---

## Download

```bash
wget https://snap.stanford.edu/data/sx-mathoverflow.txt.gz
wget https://snap.stanford.edu/data/sx-mathoverflow-a2q.txt.gz
wget https://snap.stanford.edu/data/sx-mathoverflow-c2q.txt.gz
wget https://snap.stanford.edu/data/sx-mathoverflow-c2a.txt.gz
gunzip *.gz
```

---

## How We Use It

In this project the dataset is used for **temporal centrality learning and influence prediction**:

- Edges are binned into **79 monthly snapshots** for temporal modeling
- The three edge types are encoded as **edge-type embeddings** (0=a2q, 1=c2q, 2=c2a) in the GATv2 model
- Classical centrality measures (PageRank, Degree, Closeness, Betweenness) are computed per snapshot as ground truth labels
- Independent Cascade diffusion simulation uses edge-type-dependent infection probabilities (a2q: 0.30, c2q: 0.20, c2a: 0.15)
- Train/Val/Test split: **70% / 10% / 20%** (chronological, no shuffling)

---

## Citation

```
Ashwin Paranjape, Austin R. Benson, and Jure Leskovec.
"Motifs in Temporal Networks."
In Proceedings of the Tenth ACM International Conference on
Web Search and Data Mining (WSDM), 2017.
```

---

## License

Dataset provided by SNAP Stanford for academic research use.
See [https://snap.stanford.edu/data/](https://snap.stanford.edu/data/) for full terms.
