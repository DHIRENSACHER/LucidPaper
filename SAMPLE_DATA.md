# 📚 LucidPaper Test Suite: Sample Papers

Use these pre-formatted sample papers to test the **Journal Recommender** across different academic disciplines, verify domain filtering, explore ambition modes (Conservative, Balanced, Ambitious), and observe strategic fit labels (Reach, Target, Safety).

---

### Sample 1: LucidPaper Project Proposal (NLP & Privacy Systems)
* **Domain**: Computer Science & Artificial Intelligence / NLP
* **Recommended Ambition**: Balanced
* **Expected Venue Matches**: Natural Language Processing, AI, and Software Systems journals / conferences.

**Title**:
```text
Integrated Journal Identification and Hardware-Accelerated Proofreading Suite
```

**Abstract**:
```text
Selecting an appropriate academic journal and ensuring high-quality manuscript writing are critical yet time-consuming steps in the research publication process. This project presents an integrated system that leverages Natural Language Processing (NLP) techniques to automate journal discovery and manuscript proofreading. The proposed approach analyzes a researcher's abstract to identify suitable journals by interfacing with the OpenAlex database, enabling efficient and data-driven journal recommendations. To enhance keyword extraction and topic representation, the system combines YAKE, TF-IDF, and Sentence-Transformer embeddings. A key innovation is the incorporation of a decentralized, privacy-preserving neural proofreading module that performs grammar correction, stylistic refinement, and contextual error detection without transferring sensitive manuscript data to central cloud servers.
```

---

### Sample 2: Biomedical Imaging & Deep Learning
* **Domain**: Medicine / Neuroscience / Radiology / Computer Science
* **Recommended Ambition**: Ambitious (find top Q1 medical and radiology journals)
* **Expected Venue Matches**: The Lancet, Radiology, NeuroImage, IEEE Transactions on Medical Imaging.

**Title**:
```text
Multi-Scale Attention U-Net for Automated Segmentation of Brain Lesions in High-Resolution MRI Scans
```

**Abstract**:
```text
Accurate delineation of brain lesions from multi-modal magnetic resonance imaging (MRI) is essential for neurological diagnosis, surgical planning, and treatment monitoring. However, manual annotation is labor-intensive and prone to inter-observer variability. In this work, we propose a multi-scale attention-gated 3D U-Net architecture designed to capture both fine morphological details and global context across disparate lesion volumes. The model integrates channel-spatial attention gates that suppress irrelevant background regions while emphasizing salient pathological tissue. Evaluated on the BraTS multi-institutional clinical benchmark, our network achieves an average Dice similarity coefficient of 0.892 for whole tumor segmentation and 0.841 for active tumor cores, significantly outperforming standard volumetric convolutional baselines with reduced computational overhead.
```

---

### Sample 3: Cybersecurity & Internet of Things (IoT)
* **Domain**: Computer Science / Engineering / Telecommunications
* **Recommended Ambition**: Balanced
* **Expected Venue Matches**: IEEE Internet of Things Journal, ACM Transactions on Privacy and Security, Computers & Security.

**Title**:
```text
Lightweight Cryptographic Protocols and Deep Autoencoder Intrusion Detection for Industrial IoT Networks
```

**Abstract**:
```text
Industrial Internet of Things (IIoT) infrastructures increasingly face sophisticated distributed denial-of-service (DDoS) attacks and packet injection vulnerabilities. Traditional cryptographic primitives and signature-based intrusion detection systems incur excessive latency and computational overhead when deployed on resource-constrained embedded edge nodes. This paper introduces an integrated defensive framework coupling lightweight elliptic curve authenticated key exchange with a semi-supervised deep autoencoder for real-time traffic anomaly detection. By implementing bitwise polynomial operations and hardware-aware compression, our key exchange protocol achieves a 42% reduction in memory footprint compared to standard RSA-2048 implementations. On the TON_IoT testbed, the autoencoder detects abnormal sensor telemetry with a 98.7% F1-score while maintaining sub-millisecond per-packet inference latency.
```

---

### Sample 4: Renewable Energy & Materials Science
* **Domain**: Materials Science / Chemistry / Energy / Physical Sciences
* **Recommended Ambition**: Conservative (focus strictly on high-similarity domain matches)
* **Expected Venue Matches**: ACS Applied Materials & Interfaces, Advanced Energy Materials, Solar Energy.

**Title**:
```text
Perovskite Solar Cells Enhanced by Two-Dimensional MXene Interlayers for High Power Conversion Efficiency and Moisture Stability
```

**Abstract**:
```text
Metal halide perovskite solar cells (PSCs) have demonstrated remarkable strides in power conversion efficiency (PCE), yet commercial viability remains hampered by charge-recombination losses at the interface and rapid moisture-induced degradation. Here, we demonstrate the incorporation of two-dimensional titanium carbide MXene (Ti3C2Tx) flakes as an energy-level aligning interlayer between the perovskite absorber and the hole transport layer. The high metallic conductivity and functionalized surface terminations of the MXene nanosheets passivate undercoordinated lead defects, suppress non-radiative recombination, and accelerate hole extraction kinetics. The engineered PSC device achieves a champion PCE of 23.4% with an open-circuit voltage of 1.18 V. Furthermore, unencapsulated devices retain 88% of their initial efficiency after 1200 hours of continuous operational stress under 85% relative humidity.
```

---

### Sample 5: Computational Biology & Genetics
* **Domain**: Biochemistry, Genetics and Molecular Biology / Life Sciences / Medicine
* **Recommended Ambition**: Balanced
* **Expected Venue Matches**: Bioinformatics, Nucleic Acids Research, Nature Biotechnology.

**Title**:
```text
Predicting In Vivo CRISPR-Cas9 Off-Target Cleavage via Bidirectional Recurrent Neural Networks and Chromatin Accessibility Profiling
```

**Abstract**:
```text
CRISPR-Cas9 endonuclease technology offers unprecedented precision for targeted genome modification; however, unintended double-strand breaks at off-target genomic loci pose significant risks for therapeutic translation. While in silico tools primarily assess primary nucleotide sequence mismatches, local epigenetic states—such as DNase I hypersensitivity, histone modifications, and DNA methylation—substantially modulate Cas9 binding in vivo. We present DeepOffTarget, a unified deep learning model combining bidirectional gated recurrent units (Bi-GRUs) with convolutional neural networks trained simultaneously on guide-target sequence alignment pairs and ATAC-seq chromatin accessibility data. Across multiple human cell lines, DeepOffTarget demonstrates superior area under the precision-recall curve (AUPRC = 0.914) over heuristic scoring models, facilitating safer translational gene therapies.
```

---

### Sample 6: Short Abstract Warning Test (Edge Case)
* **Purpose**: Tests backend detection of short abstracts (< 50 words).
* **Expected Warning**: `"Abstract is short (<50 words). Transactions/Letters recommendations may be less accurate."`

**Title**:
```text
A Brief Note on Graph Neural Networks for Molecular Property Prediction
```

**Abstract**:
```text
We present a minimal graph neural network framework for molecular graph representation and regression of chemical properties. Our experimental results on MoleculeNet show competitive baseline accuracy.
```
