# Pre-submission checklist

- [ ] Verify these 4 candidate citations against Google Scholar / Semantic Scholar / publisher DOI
      before adding them to `main.tex` (exact title, authors, venue, year, volume/issue, pages):
  - Waldron et al. 2011 — "Optimized application of penalized regression methods to diverse
    genomic data" (2D λ1/λ2 tuning; likely *Bioinformatics* 27(24):3399–3406).
  - Aitchison & Shen 1980 — "Logistic-normal distributions: Some properties and uses,"
    *Biometrika* 67(2):261–272.
  - Aitchison 1982 — "The Statistical Analysis of Compositional Data," *JRSS B* 44(2).
    **Double-check page range** — GPT gave 139–160, may actually be 139–177.
  - Paisley, Wang, Blei — "The Discrete Infinite Logistic Normal Distribution [for
    Mixed-Membership Modeling]." **Double-check venue** — GPT said AISTATS 2011 (PMLR 15:74–82),
    but this may actually be *Bayesian Analysis* 7(4):997–1034 (2012).
- [ ] Once verified, add confirmed citations to the `thebibliography` block in `main.tex` and cite
      them in the Literature Review (`sec:litreview`) and/or the Novelty subsection
      (`sec:discussion`). Soften the novelty claim to the more defensible, operational framing:
      treat `z` as the additive log-ratio coordinate of the two-part composition `(ρ, 1-ρ)`,
      distinguishing this from Zou & Hastie's / glmnet's bounded-mixing-parameter treatments,
      which stop at the bounded fraction and do not take the log-odds step.
- [ ] Update `main.tex` (Novelty subsection, currently: "We were unable to run a live literature
      search...") to reflect that a search was performed, once citations are locked in. Phrase any
      novelty claim as "to the best of our search" rather than an absolute claim.
- [ ] Recompile `main.tex` and confirm it still builds cleanly with no new undefined references
      (no `pdflatex`/`latexmk` available in this dev shell — use your normal toolchain: TeXstudio /
      Overleaf / MiKTeX).
- [ ] Check the target venue's LNCS page limit against the compiled page count once the literature
      review addition is in — it will add length.
- [ ] Consider one clarifying footnote in `sec:formulation` noting that Zou & Hastie's (2005)
      original `α = λ2/(λ1+λ2)` is inverted relative to the glmnet/scikit-learn convention this
      paper uses — easy to get backwards when cross-checking against the original Elastic Net
      paper.
- [ ] Final proofread pass; confirm author affiliations and target venue/series details are final.
