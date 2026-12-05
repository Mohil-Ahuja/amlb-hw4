GitHub: https://github.com/Mohil-Ahuja/amlb-hw4
Commit: 1b31a069e578fd948b3f90562276c7f73f9a74a5

# HW4 answers

**1.** AUC is the share of (holder, non-holder) pairs in which the holder scores higher. It uses only comparisons, so any increasing transformation of the cosines leaves it unchanged. A value-based alternative is the log-loss of a calibrated probability, such as a logistic function of the cosine. It shows whether a high score really means "likely buyer", which matters when the bank decides how many investors to call, not only in what order. It can mislead because calibration alone earns credit: predicting every investor's base rate scores reasonably while ranking nobody, and rare positives make small losses look good.

**2.** I minimise L = Σ_portfolio BCE(a·cos(U_m,V_s) + b_s + c_m, held) + Σ_pastIPOs BCE(a·cos(U_m,Φ_eW) + b_e, held at first quarter-end) + 3·Σ_newbuys BCE(a·cos(U_m,V_s) + c'_m, held two quarters later) + ridge, where V_s = Φ_sW + Ψ_sW₂ + E_s; ten seeds are rotated onto one and averaged. A missing holding is an ordinary negative, weighted like a positive. That is a strong reading, since absence may be unawareness. Sixteen dimensions keep the broad axes: new-issue appetite, sector, size and style. They lose niche tastes (16 components explain only 35% of holdings variance), position sizes and timing.

**3.** Yes. Test 1 ranks investors within each listing, so if investor vectors differ in their alignment with the shared stock vector, the cosine becomes an "appetite for new issues" score. In my backtests that alone gave an AUC of 0.87. Test 2 would score exactly 0.5: cos(i,A) = cos(i,B) and cos(j,A) = cos(j,B), so every comparison ties. Test 3 is also 0.5. A high Test 1 score therefore mainly shows that the model knows who buys IPOs. Matching investors to companies is shown by Test 2.

**4.**
- *Follow-on offerings and block trades:* the same vectors rank investors for an established stock's secondary sale, because holdings reveal who adds similar names. I would first want backtests on past follow-ons using allocation records, not quarter-end holdings.
- *Investor-relations targeting and peer selection:* nearby stocks are owned by similar money, giving a shareholder-overlap view of peers. I would check that this view is stable across quarters and beats a plain SIC-plus-size baseline.

**5.**
- A position can be mechanical: index-tracking sleeves, spin-off distributions, or hedges and pair legs whose short side 13F hides.
- A missing position may not mean disinterest: the investor wanted the IPO but received no allocation, sold before quarter-end, or was blocked by mandate or liquidity limits.

Better evidence would come from the bank's order books (indications of interest versus allocations), or from a test on positions still held two quarters after listing, which separates conviction from flipping.

**6.** The advantage from public 13F data would largely disappear. Every bank would call the same high-appetite investors, who would become over-solicited, demand bigger allocations or discounts, and respond less. The advantage would move to private information: order-book history, relationships, knowledge of mandates. Companies might choose banks for their reach to less-covered investors. Investors might buy token positions to get noticed. Rankings would also feed back on themselves: investors who are called more get more allocations, look more "IPO-hungry" in later 13Fs, and are called even more. Models would need to correct for that.
