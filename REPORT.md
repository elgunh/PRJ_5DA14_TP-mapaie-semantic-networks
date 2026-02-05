# Concept-Centered Semantic Network Analysis Report

**Author**: Elgun Hasanov  
**INE**: 213046868FC  
**Institution**: Institut Polytechnique de Paris, M1 Data & AI  
**Course**: PRJ_5DA14_TP Research Project  
**Supervisor**: Tiphaine Viard  

---

**Project**: PRJ_5DA14_TP - Semantic Networks in AI Ethics  
**Method**: Medeuov et al. (2020) *"Concept-centered comparison of semantic networks"*  
**Dataset**: MapAIE AI Ethics Corpus  

---

## 1. Introduction

This report presents the results of applying the concept-centered semantic network comparison method to the MapAIE corpus of AI ethics documents. The analysis compares how **EU institutions** and **private companies** use ethical concepts differently in their AI policy documents.

### Research Questions
1. Which AI ethics concepts are shared between EU institutions and private companies?
2. How do the semantic structures around these concepts differ?
3. What can overlap patterns tell us about convergence/divergence in AI ethics discourse?

---

## 2. Method Summary

### 2.1 Data Processing Pipeline

1. **Text Extraction**: Downloaded AI ethics documents (PDFs, HTML) from MapAIE URLs
2. **NLP Processing**: Tokenization, POS tagging, and lemmatization using spaCy
3. **Concept Extraction**: Created concept IDs as `lemma(pos)` (e.g., `fairness(n)`)
4. **Network Construction**: Built co-occurrence networks using sliding window (size=8)
5. **Thresholding**: Applied threshold τ=2 (edge exists if count ≥ 2)

### 2.2 Overlap Metrics

Following the paper methodology:

**Vertex Overlap**: Measures shared neighbors
```
VertexOverlap(c) = |alters_EU ∩ alters_PRIV| / min(|alters_EU|, |alters_PRIV|)
```

**Link Overlap**: Measures shared alter-alter structure
```
LinkOverlap(c) = |E_EU_alt ∩ E_PRIV_alt| / min(|E_EU_alt|, |E_PRIV_alt|)
```

---

## 3. Dataset Statistics

| Metric | Value |
|--------|-------|
| Total documents processed | 105 |
| EU institution documents | 85 |
| Private company documents | 20 |
| Unique institutions | 44 |
| Concepts analyzed (top 15%) | 373 |

### Network Statistics

| Network | Nodes | Edges |
|---------|-------|-------|
| EU Group | ~22,000 | ~557,000 |
| PRIVATE Group | ~2,500 | ~9,000 |

---

## 4. Results: Figure 3 Analysis

### 4.1 Overlap Summary (Top Concepts)

| Concept | Vertex Overlap | Link Overlap |
|---------|----------------|--------------|
| involve(v) | 0.981 | 0.950 |
| algorithm(n) | 0.968 | 0.919 |
| development(n) | 0.962 | 0.916 |
| risk(n) | 0.922 | 0.886 |
| fairness(n) | 0.740 | 0.721 |
| privacy(n) | 0.812 | 0.836 |

**Total concepts analyzed**: 373 (top 15% by degree centrality in PRIVATE network)

### 4.2 Interpretation

**High Vertex + High Link Overlap**: `involve(v)`, `algorithm(n)`, `development(n)`
- Both groups use these concepts with similar neighbors AND similar structure
- Suggests convergence on core AI development and process terminology

**High Vertex + Moderate Link Overlap**: `risk(n)`, `privacy(n)`
- High degree of shared conceptual neighbors with mostly shared structure
- Indicates alignment on risk and privacy discourse across sectors

**Moderate Overlap**: `fairness(n)`
- ~74% vertex overlap with ~72% link overlap
- Some divergence in how fairness is contextualized across groups

---

## 5. Selected Concepts for Visualization

Three concepts were automatically selected to illustrate different regions of the overlap space:

### 5.1 `involve(v)` - High-High Region
- **Vertex Overlap**: 0.981
- **Link Overlap**: 0.950
- **Interpretation**: Process-related terminology highly shared across both groups; indicates convergence on how stakeholder involvement is discussed

### 5.2 `board(n)` - Governance Concept
- **Vertex Overlap**: High
- **Link Overlap**: High
- **Interpretation**: Governance and organizational terminology shows strong alignment; both groups discuss boards in similar contexts (oversight, ethics boards, advisory boards)

### 5.3 `useful(a)` - Qualitative Assessment
- **Vertex Overlap**: Moderate-High
- **Link Overlap**: Moderate
- **Interpretation**: Evaluative language shows some divergence in how "usefulness" is contextualized across AI ethics documents

---

## 6. Limitations

1. **Data Imbalance**: 20 private company documents vs 85 EU documents (improved from initial 2)
2. **Download Failures**: Some documents failed to download (HTTP errors, PDF parsing issues)
3. **Threshold Sensitivity**: Results depend on threshold τ=2; different thresholds may reveal different patterns
4. **Window Size**: Fixed at 8 concepts; larger windows might capture broader semantic relationships
5. **Language Model**: Uses spaCy en_core_web_sm; larger models may improve concept extraction quality

---

## 7. Future Work

1. Download more private company documents to balance the dataset
2. Experiment with different threshold values (τ = 5, 10, 15)
3. Add temporal analysis to track concept evolution
4. Include "OTHER" group (civil society, academia) in comparison
5. Apply named entity recognition to identify specific organizations/technologies

---

## 8. Conclusion

The concept-centered comparison method successfully identified patterns in how EU institutions and private companies use AI ethics concepts. Despite data limitations, the analysis reveals:

1. **Convergence** on legal/regulatory terminology (`article`)
2. **Structural divergence** in risk conceptualization
3. **Distinct usage** of technical terms (`layer`)

These findings suggest that while both groups share a common vocabulary for AI ethics, the semantic structures they construct around these concepts can differ significantly.

---

## References

1. Medeuov, D., Roth, C., Puzyreva, K., & Basov, N. (2020). Concept-centered comparison of semantic networks. In *Proceedings*.

2. MapAIE Dataset documentation (see `resources/mapaie-datasheet.pdf`)

---

## Appendix: Output Files

All outputs are available in the `outputs/` directory:

### Figures
- `figures/figure3_overlap_scatter.png` - Main comparison plot (373 concepts)
- `figures/concept_involve_v_unionlayout.png` - Involve concept visualization
- `figures/concept_board_n_unionlayout.png` - Board concept visualization  
- `figures/concept_useful_a_unionlayout.png` - Useful concept visualization

### Networks
- `networks/EU_group/` - Aggregated EU network (GraphML + CSV)
- `networks/PRIVATE_group/` - Aggregated PRIVATE network (GraphML + CSV)
- `networks/institution_*/` - 44 individual institution networks

### Concept-Centered Analysis
- `concept_centered/` - **375 concept directories**, each containing:
  - `analysis.json` - Detailed overlap statistics
  - `EU_nodes.csv`, `EU_edges.csv` - EU ego network
  - `PRIVATE_nodes.csv`, `PRIVATE_edges.csv` - PRIVATE ego network

### Summary Data
- `overlaps.csv` - All 373 concept overlap metrics

