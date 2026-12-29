# A Neural-Network Surrogate of XFOIL Trained on Airfoils Selected by Geometry

December 2026

## Abstract

A neural-network surrogate of XFOIL is developed for two-dimensional airfoil sections and evaluated on sections that it did not see in training. The training data are XFOIL polars at five Reynolds numbers from 1×10⁵ to 1×10⁷ and 41 angles of attack from −5° to 15° for 1,625 sections of the UIUC Airfoil Coordinates Database, each represented by 18 class-shape transformation parameters. The sections were selected by geometric screening criteria alone, never by whether the solver converged, so that the measured accuracy describes the whole corpus rather than the sections that XFOIL resolves readily. In five-fold cross-validation grouped by airfoil, a fully connected network reaches a mean absolute error of 0.034 in lift coefficient, 0.0019 in drag coefficient, and 0.0045 in moment coefficient, on par with the published NeuralFoil surrogate on the same sections. A linear shape correction motivated by thin-airfoil theory reduces the mean absolute error in lift by 56 % relative to a geometry-free baseline. The error grows with the distance from a section to the closest training airfoil, and is about four times the average beyond 0.02 chord. In a nested experiment, the spread of an ensemble of five networks ranks predictions by their error but understates it: it must be enlarged by a factor of 1.36 to contain the XFOIL value in 68 % of cases. The final model, the average of the five networks, returns a polar about 86 times faster than XFOIL and is deployed as a web service. Every result is rebuilt from a clean copy of the repository with public data.

## Nomenclature

| Symbol | Definition |
| --- | --- |
| c | chord |
| c\_d | section drag coefficient |
| c\_l | section lift coefficient |
| c\_m | section pitching-moment coefficient about the quarter chord |
| d(A,B) | shape distance between sections A and B, fraction of chord |
| d\_j | shape distance from airfoil j to the closest training airfoil |
| e\_j | MAE of airfoil j |
| N | number of out-of-fold points |
| n\_crit | critical amplification exponent of the eⁿ transition criterion |
| R | rank among the airfoils; R̄, mean rank |
| Re | Reynolds number based on chord |
| x | chordwise coordinate |
| y\_i | XFOIL label of point i |
| ŷ\_i | prediction for point i by the network that did not see its airfoil |
| ŷ\_k | prediction of network k; ȳ, mean of the five predictions |
| z\_c(x) | camber line |
| z\_s(x) | surface coordinate, s = upper or lower |
| α | angle of attack, deg |
| α\_L0 | zero-lift angle of attack |
| θ | transformed chordwise coordinate, x = (c/2)(1 − cos θ) |
| ρ\_S | Spearman rank correlation coefficient |
| σ | spread: standard deviation of the five networks' predictions |

| Abbreviation | Meaning |
| --- | --- |
| CST | class-shape transformation |
| DVC | Data Version Control |
| MAE | mean absolute error |
| RANS | Reynolds-averaged Navier–Stokes |
| UIUC | University of Illinois Urbana-Champaign |

## I. Introduction

XFOIL \[1\] couples an inviscid panel method with an integral boundary-layer formulation, and it remains the most widely used tool for the analysis of two-dimensional airfoil sections at low speed. A single polar takes about a second, and some of its points fail to converge. That cost and those failures matter wherever many polars are needed: in the selection of a section from a catalog, in preliminary estimates, in optimization loops, and in approximate wing methods such as lifting-line theory, which need the section characteristics at many spanwise stations and flow conditions. A surrogate trained on XFOIL solutions can return a complete polar in milliseconds and always returns an answer.

NeuralFoil \[2\] demonstrated such a surrogate: a neural network that predicts the lift, drag, and moment coefficients computed by XFOIL from the 18 parameters of a class-shape transformation (CST) of the section \[3\]. The present paper describes an independent surrogate built on the same representation. It differs from NeuralFoil in its training data, which are real sections of the UIUC database rather than synthetic blends, in the way its accuracy is measured, and in the confidence indicators it reports (Sec. IV.C). Its training data were generated for this work. They are XFOIL polars at five Reynolds numbers from 1×10⁵ to 1×10⁷ and 41 angles of attack from −5° to 15°, for the 1,625 sections of the UIUC Airfoil Coordinates Database \[4\] that pass a set of geometric screening criteria: 333,125 points in all, of which 295,326 converged. Each point is one section at one Reynolds number and one angle of attack. The model is a fully connected network of five hidden layers of 1,024 units (Sec. IV.A). On airfoils that it did not see in training, its mean absolute error is 0.034 in lift coefficient, about 0.3° of angle of attack, 0.0019 in drag coefficient, and 0.0045 in moment coefficient. This is on par with NeuralFoil on the same sections (0.033, 0.0019, and 0.0049), which serves as a reference rather than a competitor. The final model averages five such networks, returns a polar about 86 times faster than XFOIL on two CPU threads, and is deployed as a web service. Throughout, accuracy is measured against XFOIL, not against experiment.

The decision that mattered most concerned the data rather than the model. Every airfoil was admitted or excluded on the basis of its geometry alone, and never on whether XFOIL converged. The criteria exclude files that do not describe a single closed section, sections thinner than 4 % or thicker than 30 % of chord, and files whose points leave gaps that the shape fit cannot bridge (Sec. II). A selection conditioned on convergence would have restricted the measured accuracy to airfoils that XFOIL finds easy, with no warning to the user. Failures met on an initial test set of 20 sections, before the full corpus was analyzed, and one met later through the network, were traced back to defects in the coordinate files. Each defect became a geometric screening criterion, defined on the shape alone and applied to every airfoil, so that a failure could prompt a criterion but never removed an airfoil by itself.

A surrogate's speed comes at the price of an approximation error, and most of this paper is about measuring that error. The work follows the pipeline from coordinate file to deployed model. The coordinate files are screened by geometry (Sec. II), and the sections that pass are analyzed with XFOIL at one fixed configuration, whose properties the surrogate inherits (Sec. III). A fully connected network is trained on the shape parameters, the Reynolds number, and the angle of attack, and its size is selected on validation data (Sec. IV). Before the network, a gradient-boosted tree model (LightGBM \[5\]) was trained as an intermediate step. It was not tuned, and it is kept as a reference for the network's gain (Sec. VI). Every airfoil is then scored by a network that did not see it, against a model that uses no geometry and a baseline from thin-airfoil theory (Sec. V), and the results, including the sections on which the models fail, are reported in Sec. VI. Section VII describes how every result is rebuilt from a clean copy of the repository and how the final model is deployed, and Sec. VIII measures how far the two confidence indicators reported with each prediction can be trusted.

The paper makes the following contributions:

1. A dataset of XFOIL polars over the UIUC corpus, selected by geometry alone, with a convergence flag on every point and a measure of low-Reynolds-number oscillation on every polar (Secs. II and III).
2. An evaluation protocol in which every airfoil is scored by a model that never saw it, with a floor that uses no geometry, a baseline from thin-airfoil theory, a noise threshold fixed before any comparison, hyperparameters selected on validation data only, and a measured effect of duplicate sections (Secs. IV and V).
3. A hierarchy of models showing that thin-airfoil theory alone accounts for more than half of the airfoil-to-airfoil variation in lift, and an analysis of the cases on which the learned models fail (Sec. VI).
4. A pipeline in which every result is rebuilt from a clean copy of the repository with publicly available data and checked against stated tolerances (Sec. VII).
5. A calibration of the two confidence indicators reported with each prediction: the spread of the five networks and the distance to the closest training airfoil (Sec. VIII).

Section IX states the limitations of the surrogate and the next milestone, labels computed on the fitted shapes, and Sec. X concludes.

## II. Corpus Selection by Geometry

The methodological decision with the largest effect on the dataset was the rule that governs which airfoils enter it: every exclusion criterion is geometric and is evaluated on the coordinate file before XFOIL \[1\] is run. No airfoil is excluded because the solver failed to converge, failed to terminate, or returned a polar judged implausible.

The rationale is twofold. First, the UIUC Airfoil Coordinates Database \[4\] spans approximately a century of airfoil design, digitized by many contributors without common conventions for point distribution, normalization, or trailing-edge treatment. The coordinate files therefore require auditing before they can serve as solver input. Second, a selection conditioned on the solver outcome would restrict the population on which the model error is estimated to airfoils that XFOIL resolves readily, and the reported accuracy would no longer describe the corpus.

XFOIL had not been used before this work, so it was first run on an initial test set of 20 sections, chosen by hand from the audited files, five of them deliberate edge cases meant to probe its limits. The configuration of Sec. III.A was settled on this set, and so were the two thickness limits, which were then applied to all 1,665 files before the full corpus was analyzed. The limits were prompted by sc20402, a section of 2 % thickness on which 3 of 41 points converged at Re = 1×10⁶, and the section of Sec. II.B, whose converged solution has no physical meaning. A minimum point count was also proposed on this set and later withdrawn (Sec. II.A). The criterion for files that are not a single closed section comes from the audit of the files alone. The only criteria prompted by a section outside the test set are the two gap criteria. They followed an absurd prediction of the network for b707b, after the full corpus had been analyzed, and were traced back to the shape fit, a defect that could have been found before any solve (Sec. II.C). The criteria are reported here with how they were found, because the order of discovery is part of the method. What the rule excludes is the removal of an airfoil by its own simulation outcome. A failure may prompt a criterion, but the criterion is then defined on the geometry alone, justified independently of the solver, and applied to every file alike. In the pipeline as it now stands, all the criteria, the gap criteria included, are evaluated before XFOIL is run. Table 1 lists them, and Fig. 1 shows the resulting composition of the corpus. The subsections describe how each criterion arose and one case that illustrates what the rule retains.

*Table 1 Geometric screening criteria, evaluated on each coordinate file. Files: the number removed by each criterion and by none listed above it, of 1,665.*

| Criterion | A file is excluded when | Files | Prompted by | Reason, independent of any solution |
| --- | --- | --- | --- | --- |
| Not a single closed section | it holds more than one element, its contour is open, or its chord does not run from 0 to 1, as for the separate elements of slotted configurations | 13 | The geometric audit of all files | Neither 18 CST parameters nor a single-element solution can represent it |
| Thickness floor | its maximum thickness is below 4 % of chord | 12 | sc20402, 2 % thick: 3 of 41 points converged at Re = 1×10⁶ | A small leading-edge radius gives a strong suction peak and leading-edge separation at small incidence, which the panel discretization and the integral formulation resolve poorly |
| Thickness ceiling | its maximum thickness exceeds 30 % of chord | 12 | fx79w660a (Sec. II.B) | The boundary layer lies outside the range of the integral formulation |
| Gap at the trailing edge | its last point lies more than 0.15 chord ahead of the trailing edge | 2 | b707b (Sec. II.C) | The CST fit extrapolates across the gap |
| Interior gap | two consecutive points on one surface are more than 0.25 chord apart | 1 | b707b (Sec. II.C) | The CST fit is unconstrained across the gap |

![Flow of the 1,665 UIUC coordinate files through the geometric screens to the 1,609 airfoils with converged points](../results/figs/m6/fig1_corpus_flow.png)

*Fig. 1 Composition of the airfoil corpus after each screening stage. Every exclusion is geometric; the 16 airfoils that never converge are retained in the manifest but contribute no data.*

### A. Withdrawn Criterion: Minimum Point Count

In the initial test set, two of three profiles representing different Boeing 737 wing cross-sections along its wingspan converged at none of the requested angles of attack, and the third at 95 % of them. Because these files contain approximately 45 coordinate points each, the failures were first attributed to coarse digitization, and a minimum point count of 50–60 was proposed as an exclusion criterion.

The cause was subsequently identified as the angle-of-attack sweep itself. The sweep began at α = −5° and advanced upward, so that each solution was initialized from a boundary-layer state computed near negative stall. The sweep was revised to begin at α = 0°, the most benign condition for any section, and to march outward in both directions. The rationale is analogous to the initialization of an unsteady simulation from a converged steady solution: each increment in incidence perturbs the solution, and convergence is most robust when the perturbations are applied in small steps from a well-conditioned initial state.

With the revised sweep, the converged fraction increased from 0 % to 100 % for b737c and from 0 % to 97.6 % for b737d, and the computed lift-curve slopes of the three sections, 0.110–0.112 per degree, agree with the thin-airfoil value of 0.110 per degree \[6\]. The proposed point-count criterion would have excluded several hundred valid files on account of a deficiency in the simulation procedure rather than in the geometry. The case established a principle applied throughout this work: artifacts of the solution procedure must be ruled out before a failure is attributed to the input geometry.

### B. Thickness Limits

The section fx79w660a, with a maximum thickness of 66 % of chord, is reported by XFOIL as converged at all 41 angles of attack. Its lift coefficient increases to 0.298 at α = 4°, decreases to 0.273 and then 0.228 at the following angles, and subsequently increases again. The depth of this non-monotonic excursion, 0.15, exceeds that of every other section in the initial test set by more than an order of magnitude.

XFOIL couples an inviscid panel solution with an integral boundary-layer formulation \[1\]. At large surface curvature, the strong adverse pressure gradient produces a boundary layer whose thickness, or extent of separation, lies outside the range for which the integral formulation was developed. A converged solution in this regime is purely numerical, and independent verification, for example by a Reynolds-averaged Navier–Stokes computation, would be required before such a polar could be accepted.

The remedy adopted was a ceiling on maximum thickness applied to every file, rather than the exclusion of fx79w660a alone. The value of 30 % of chord was selected by judgment, as a compromise that retains thick sections of practical interest while excluding the regime in which the integral formulation is least reliable. This criterion removes 12 airfoils. The thickest sections were also found to carry the largest trailing-edge thicknesses, which provides independent support for the threshold.

A floor of 4 % of chord applies the same reasoning at the other end of the range. It was prompted by sc20402, a section of 2 % thickness on which 3 of 41 points converged at Re = 1×10⁶. For conventional sections the leading-edge radius scales with the square of the thickness, about 1.1 (t/c)² of chord in the NACA four-digit family \[6\], so it falls from 0.016 chord at 12 % thickness to 0.0018 chord at 4 % and 0.0004 chord at 2 %. A small radius produces a strong suction peak and separation at the leading edge at small incidence, which the panel discretization and the integral formulation resolve poorly. Thickness serves here as a proxy for the leading-edge radius, and the value of 4 % was again selected by judgment. This criterion removes 12 airfoils.

### C. Gap-Based Screening Criteria

At a later stage, the neural network predicted a drag coefficient of approximately 5.5 × 10¹¹ for b707b. The diagnosis followed the processing pipeline from its input forward, on the principle that a non-physical output is first traced to the input before it is attributed to the model. The coordinate points were consistent with a valid section. The subsequent stage, the class-shape transformation (CST) fit \[3\], was not: the section reconstructed from the fitted parameters exhibited intersecting upper and lower surfaces.

Neither file covers the aft section: b707b has no points between 60 % chord and the trailing edge, and b707c has none aft of 70 % chord. The fit is therefore unconstrained over those intervals. The existing screening criterion for discontinuities measured gaps relative to each file's own median point spacing and therefore did not detect files that are sparse throughout.

The defect could have been detected without any simulation. Each fit had been checked by its residual at the coordinate points of the file, where a least-squares fit is constrained, and b707b passed that check. Only a reconstruction on a dense grid of chordwise stations shows the intersecting surfaces in the interval that has no points. Every fit is now reconstructed and checked on such a grid (`scripts/cst_shape_check.py`), and the gap criteria below exclude the files whose fits cannot be checked against points.

A controlled test, in which gaps were introduced into otherwise complete files and the fit was repeated, showed that the location of a gap matters more than its length. A gap of 0.4 chord bounded by points on both sides displaced the fit by at most 0.07 chord, whereas the same gap extending to the trailing edge displaced it by up to 1.08 chord. The difference follows from the CST class function, which vanishes at the trailing edge: a gap that terminates there must be bridged by extrapolation rather than interpolation.

Two absolute screening criteria were consequently introduced, one for gaps that terminate at the trailing edge and one for interior gaps. Each threshold lies within the empty interval between the largest gap in a file that is fitted correctly and the smallest gap in a file that is not. Together the two screening criteria exclude three files.

### D. Retained Cases

The rule applies symmetrically: an airfoil that passes the geometric screening criteria is retained regardless of the outcome of the simulation. Sixteen airfoils fail to converge at any angle of attack; they remain in the manifest and are reported, but contribute no data. The section s9104 is retained in the training data despite labels that are apparently non-physical (Sec. VI.C): its lift coefficient increases by approximately 1.3 between Re = 10⁶ and Re = 10⁷ and reaches 2.8.

No geometric screening criterion identifies either case, and their exclusion on the basis of the simulation outcome would bias the error estimate toward airfoils that XFOIL resolves readily. The cost of this consistency is reported rather than concealed: s9104 remains among the airfoils with the largest error for every model trained in this work (Sec. VI). Section IX describes a further extension of the principle, in which XFOIL is run on the fitted shape itself, so that the solver and the model operate on the same geometry.

## III. XFOIL as a Source of Training Labels

The training labels are XFOIL 6.99 \[1\] solutions computed at a single, fixed solver configuration. The dataset therefore defines a numerical target, XFOIL at that configuration, and not the physical flow: the surrogate is trained and evaluated against XFOIL. This section describes the configuration, what the convergence flag does and does not certify, and two systematic properties of the labels that the surrogate inherits.

### A. Solver Configuration

The configuration is summarized in Table 2. Each of the 1,625 airfoils that pass the geometric screening criteria (Sec. II) is analyzed at five Reynolds numbers and 41 angles of attack, 333,125 requested points in total.

*Table 2 XFOIL configuration used for every label in the dataset.*

| Parameter | Value | Basis |
| --- | --- | --- |
| Panel nodes | 160 | XFOIL default; no non-terminating solves in the panel study |
| Transition criterion, n\_crit | 9 | XFOIL default; average wind-tunnel disturbance level \[7\] |
| Mach number | 0 | incompressible |
| Reynolds number | 1×10⁵, 3×10⁵, 1×10⁶, 3×10⁶, 1×10⁷ | half-decade steps |
| Angle of attack | −5° to 15° in 0.5° steps (41 points) |  |
| Sweep order | from 0° outward, in both directions | Sec. II.A |
| Iteration limit | 200 per point | XFOIL default is 10 |
| Retry | one cold start per unconverged point |  |
| Time limit | 10 s per sweep |  |

The number of panel nodes was selected in a study at 160, 200, 260, and 320 nodes on the initial set of 20 test sections. At 160 nodes no solve failed to terminate. At each of the higher counts, 3 of the 20 sections entered non-terminating solves that could not be predicted from their geometry, which would have introduced a failure mode with no means of control. The computed coefficients changed monotonically with the panel count, with deviations roughly halving at each step and no plateau, so panel independence was not reachable within a practical cost. The median spread in lift coefficient across the four panel counts, 0.0017, is about 20 times smaller than the surrogate's error (Sec. VI), so the fixed discretization bias is negligible for the present purpose. The panel count is never varied within the dataset: a point recovered at a different count would carry a systematic offset correlated with the difficulty of the case.

The Reynolds-number and angle-of-attack ranges cover most practical applications of single-element airfoils, and their extent was also limited by the cost of generating the data and training the models. The transition criterion n\_crit = 9 is the XFOIL default, which corresponds to an average wind-tunnel disturbance environment \[7\] and is the customary choice when no freestream-turbulence data are available. The surrogate therefore predicts free transition under that environment only; it does not represent forced transition or other disturbance levels.

### B. Meaning of the Convergence Flag

Every point carries a convergence flag, and only converged points are used for training. The flag certifies numerical convergence only: the XFOIL iteration reduced its residual below tolerance within the iteration and time limits. It does not certify that the solution is physical, and Secs. II.B and II.D present converged solutions that are not. The iteration limit of 200, twenty times the XFOIL default, provides margin for valid cases that converge slowly.

The cold-start retry gives each unconverged point a second attempt from a different initial state before it is declared unconverged, a measure motivated by the sensitivity to the sweep path described in Sec. II.A. The retry recovers labels, not physical validity: one of the points it recovered belongs to fx79w660a (Sec. II.B). Each point therefore records the route by which it converged, the outward march or the cold retry, so that recovered points can be examined separately. In the full generation run, 295,326 of the 333,125 requested points converged (88.7 %), 4.25 % of the 8,140 sweeps reached the time limit, and the retry recovered 54 % of the points to which it was applied.

### C. Low-Reynolds-Number Oscillation

A systematic review of the results for non-physical behavior revealed that, at Re = 1×10⁵, the lift and drag coefficients of many polars oscillate with a period of two grid steps in angle of attack. The oscillation was quantified with a scale-free score, the mean absolute second difference divided by twice the mean absolute first difference, evaluated on evenly spaced triples only. It equals 0 for a straight line and 1 for a pure sawtooth. Its median decreases monotonically with Reynolds number, from 0.25 at 1×10⁵ to 0.03 at 1×10⁷ (Fig. 2), and polars at high Reynolds number score 0.02–0.05, which serves as an empirical null.

![Median oscillation score of the lift polars against Reynolds number, with the null band of high-Re polars](../results/figs/m6/fig2_oscillation_re.png)

*Fig. 2 Median oscillation score of the lift polars against Reynolds number. The shaded band is the range of polars at high Reynolds number, used as the null. Data: NOTES, 12 Sep.*

The geometry is excluded as the cause: 357 airfoils score below 0.05 at 1×10⁷ and above 0.3 at 1×10⁵, from the same coordinate file, panel distribution, and command sequence. The sweep is also excluded: restarting XFOIL independently at every angle reduced the score of the six most severe cases by only about 20 %, leaving them 15–30 times above the null. The oscillation is therefore a property of XFOIL at low Reynolds number, consistent with a laminar separation bubble whose reattachment point is hypersensitive to incidence and is resolved on discrete panel nodes. At the same Reynolds number the median lift-curve slope is 0.125 per degree, above the inviscid thin-airfoil value of 0.110. This is physical, since a bubble that shortens with incidence acts as added camber.

In keeping with the rule of Sec. II, no polar is excluded or down-weighted on the basis of the oscillation. The score is published with the dataset as a per-polar reliability measure, so that errors can be reported by its severity.

### D. Angle-of-Attack Reference Frame

The processing pipeline rotates each section so that its chord line is horizontal before the CST fit, whereas the coordinates supplied to XFOIL were not rotated. XFOIL therefore measured the angle of attack in the frame of each coordinate file, while the shape inputs of the surrogate describe the section in the chord-line frame. XFOIL can level the chord line itself, with the DERO command of its geometry-design menu, but the driver did not use it. The discrepancy is negligible for most files; about 30 airfoils are rotated by more than 1°, 6 by more than 2°, and stcyr234 by 3.67°. The affected files are predominantly sections from the 1910s and 1920s, defined against a flat lower-surface datum, and supercritical sections whose curvature toward the rear (aft camber) leaves the trailing edge well above or below the horizontal line through the leading edge, so that the line joining the two edges, the chord line, is tilted relative to the file's axes.

Two independent observations bound the effect. For stcyr234, the NeuralFoil \[2\] polar, computed from the chord-frame shape, aligns with the XFOIL polar only after a shift of 2.65–3.45° in angle of attack, about 80 % of the rotation. More directly, sc1094r8 and sc1095r8 are the same section, identical to within 10⁻⁵ chord after normalization, but the sc1095r8 file is rotated by −0.997° (nose down). Its lift coefficient is lower by 0.108–0.117 at every angle for Re ≥ 1×10⁶, with a standard deviation of at most 0.009 across angles: one degree of lift, as expected (Fig. 3). When the angle of attack of sc1095r8 is measured from its chord line, the two polars at Re = 1×10⁶ agree to within 0.005 on average and 0.012 at most. Since both files map to the same input, the surrogate cannot distinguish them, and each is predicted with an error of about 0.12 in lift coefficient.

![Lift polars of sc1094r8 and sc1095r8 at Re = 1e6, in the file frame and from the chord line](../results/figs/m6/fig3_sc109x_frame.png)

*Fig. 3 Lift polars of sc1094r8 and sc1095r8, two coordinate files of one section, at Re = 1×10⁶. (a) Against the angle of attack in the frame of each file, as XFOIL computed them. (b) With the angle of attack of sc1095r8 measured from its chord line, which its file rotates by −0.997°. Converged points only, from the project dataset.*

The deployed model measures the angle of attack from the chord line and reports the rotation of each input file. Relabelling the training data in the chord-line frame is described in Sec. IX.

## IV. Surrogate Model

The surrogate is a fully connected neural network that maps the shape of an airfoil and a flow condition to its lift, drag, and moment coefficients. This section describes what every network trained in this work has in common: its inputs and outputs, the partition of the data, the architecture, and the training procedure (Sec. IV.A). It then describes how the size and regularization of the final networks were selected (Sec. IV.B), and how the surrogate differs from NeuralFoil (Sec. IV.C).

### A. Inputs, Outputs, and Training

The inputs are the 18 CST parameters of the section in the chord-line frame (eight weights for each surface, the leading-edge weight, and the trailing-edge thickness), the base-10 logarithm of the Reynolds number, and the angle of attack. The outputs are the lift coefficient, the base-10 logarithm of the drag coefficient, and the pitching-moment coefficient. The drag coefficient is learned in logarithmic form because it varies by more than an order of magnitude across the dataset, and a loss on the coefficient itself would be dominated by the high-drag points at low Reynolds number and beyond stall. Each of the 20 inputs and 3 outputs is standardized to zero mean and unit variance with statistics computed on the training split alone, so that no validation or test airfoil influences the scaling and the three coefficients carry comparable weight in the loss.

The data are partitioned by airfoil, not by point. The points of one airfoil, at five Reynolds numbers and up to 41 angles of attack, are strongly correlated: a model trained on some points of a polar and tested on the others interpolates along a curve it has already seen, and its error measures interpolation in angle of attack rather than prediction for a new section. Each airfoil is therefore assigned, with all of its points, to one of five folds. Each fold serves once as the test set of a network trained on the other four, so that every airfoil is scored exactly once. These out-of-fold predictions are pooled to compute every error reported in Secs. VI and VIII.

The assignment was drawn once, by a seeded random shuffle of the airfoil list into five folds of 325 or 326 airfoils, and is stored in the repository as a file that is verified rather than regenerated (Sec. VII). The shuffle is necessary because the list is alphabetical and consecutive names are often variants of one section, which a deterministic split of the list would place together. The file was drawn for the first manifest of 1,628 airfoils; the present manifest removes three (Sec. II.C) and leaves every other assignment unchanged. All models, including the NeuralFoil reference \[2\], are scored on identical points, so that every comparison between them is paired. Only converged points are used: 295,326 points from 1,609 airfoils.

Within the four training folds, one fifth of the airfoils, again drawn with a fixed seed, is held out as a validation split that determines when training stops, and the network is fitted to the remainder. The validation split is drawn by airfoil for the same reason as the folds. The linear baseline (Sec. V.A) is fitted to the same training split and does not use the validation airfoils, so that no baseline sees more airfoil shapes than the models with which it is compared.

Every network has the same form: fully connected hidden layers of equal width, with the SiLU activation x/(1 + e⁻ˣ) between them, and a linear output layer. Training minimizes the mean squared error of the standardized outputs with the AdamW optimizer, at a constant learning rate of 10⁻³, in batches of 1,024 points. It stops when the validation MAE has not improved for 30 epochs, at most 500, and restores the weights of the best epoch. The stopping metric was changed from the validation mean squared error to the MAE before any result under the new rule existed, after one validation airfoil was found to contribute 43 % of the squared-error criterion and, in effect, to choose the stopping epoch. This airfoil, b707b, has an ill-conditioned shape fit and was later removed by the screening criterion of Sec. II.C. The MAE gives every point a linear rather than a quadratic weight, and it is the metric that is reported. The training loss was not changed. Training is bit-reproducible on the development hardware (Sec. VII).

The final model averages the predictions of the five fold networks and reports their spread beside each prediction (Secs. VII.C and VIII). Its error on a new section cannot be measured on this corpus, since every corpus airfoil was in the training set of four of the five. Section VIII.B describes the nested experiment used to estimate it.

### B. Hyperparameter Selection

The hyperparameters of the network were selected on the validation split of fold 0 alone, in a sweep whose budget was limited in advance to 30 training runs, all of which are recorded. The selection script removes the test airfoils of fold 0 before any other operation, asserts their absence, and computes no test metric. The sweep proceeded in rounds: capacity (width and learning rate), regularization (weight decay and learning rate), and depth and learning-rate schedule, with a one-step extension of any axis whose best value lay at the edge of its grid. The three leading configurations were then repeated with two further seeds each. Configurations were ranked by the validation MAE in standardized units, averaged over the three coefficients, which is also the early-stopping criterion. The seed-to-seed standard deviation of this quantity, 2.7 % of its mean, implies that single-seed differences below about 5 % are not resolved. The rule for the replicated configurations, stated before they were run, required a difference of 4.5 % between three-seed means and otherwise preferred the shallower network.

The sweep started from the untuned network, which has three hidden layers of 256 units and a weight decay of 10⁻⁴. The selected network has five hidden layers of 1,024 units and a weight decay of 10⁻², and it keeps the learning rate of 10⁻³ (Table 3). With three seeds each, depth 5 improved on depth 3 by 8.7–10 %, and every depth-5 seed scored below every depth-3 seed. A width of 2,048 improved on 1,024 by 2.2 %, within the noise, at four times the parameter count, and was not adopted. A schedule that halves the learning rate when the validation error stalls gained 1.4 %, also within the noise, and the learning rate was kept constant. Depths beyond five were not explored, because the budget was exhausted. The gradient-boosted tree model (LightGBM), the intermediate step trained before the network, was not tuned, so the like-for-like comparison between the two model classes is between it and the untuned network.

The selection is not nested: the training and validation airfoils of fold 0 include airfoils that are test airfoils of folds 1–4, so the configuration was chosen with indirect access to data on which it is later scored. With 30 configurations over three hyperparameters, the resulting optimism is expected to be far below the noise threshold, but it has not been measured.

*Table 3 The untuned network, trained before the sweep, and the tuned network selected by it, whose five fold instances form the final model. Both are scored in Sec. VI.A.*

|  | Untuned network | Tuned network |
| --- | --- | --- |
| Hidden layers | 3 | 5 |
| Units per hidden layer | 256 | 1,024 |
| Weight decay | 10⁻⁴ | 10⁻² |
| Trainable parameters | 137,731 | 4,222,979 |
| Common to both | SiLU activation and a linear output layer; AdamW at a constant learning rate of 10⁻³; batches of 1,024 points; mean squared error of the standardized outputs; early stopping on the validation MAE, with a patience of 30 epochs and at most 500 | The same |

### C. Comparison with NeuralFoil

NeuralFoil \[2\] uses the same 18-parameter CST representation, fitted with the same open-source library, AeroSandbox \[8, 9\], and the same activation function, but it differs in its data, its architecture, and the way its accuracy is measured (Table 4). Its training shapes are synthetic: each is a weighted blend of three parent airfoils from a database of 2,174 sections, most of them from the UIUC database, with a random scaling of thickness and a random perturbation of the CST parameters. Its flow conditions are drawn at random over a much wider range, including the transition criterion and forced transition, and it was trained on about 15 times more converged points. Its accuracy is reported against XFOIL on a random 5 % of the generated cases and on an airfoil outside its parent database, without a baseline that uses no geometry or first-order theory. In this paper both surrogates are scored on the same out-of-fold points of the UIUC corpus (Sec. VI.B).

*Table 4 This surrogate and NeuralFoil compared. NeuralFoil's entries are for its large model, the one scored in Sec. VI.B, and are taken from \[2\].*

|  | This work | NeuralFoil \[2\] |
| --- | --- | --- |
| Training shapes | 1,625 UIUC sections that pass the geometric screening criteria (Sec. II) | Synthetic blends of three parents from 2,174 sections, mostly UIUC, with thickness scaled and CST parameters perturbed |
| Flow conditions | 5 Reynolds numbers from 1×10⁵ to 1×10⁷, 41 angles from −5° to 15°, n\_crit = 9, free transition, Mach number 0 | Random: 95 % of angles from −17° to 18°, 95 % of Reynolds numbers from 1.9×10³ to 2.6×10⁸, n\_crit from 0 to 18, forced transition in 20 % of cases, Mach number 0 |
| Converged points | 295,326 | About 4.4 million, of 7.9 million cases (56 %) |
| Unconverged points | Excluded from training, flagged in the dataset | Excluded from the physical outputs, used to train a confidence output |
| Inputs | 18 CST parameters, log₁₀ Re, α | 18 CST parameters, ln Re, sin 2α, sin² α, cos α, n\_crit, two forced-transition locations |
| Outputs | Lift, log₁₀ of drag, and moment coefficients | A confidence, the lift, ln of drag, and moment coefficients, two transition locations, and three boundary-layer quantities at 64 stations |
| Network | 5 hidden layers of 1,024 units, SiLU | 3 hidden layers of 128 units, Swish (SiLU), with symmetry in angle of attack built into the architecture |
| Training | Mean squared error, AdamW, early stopping on validation airfoils | Weighted Huber loss, RAdam, trained until the test loss levels off |
| Evaluation | Five-fold cross-validation grouped by airfoil, against a geometry-free floor and a thin-airfoil baseline | Random 95/5 split of the generated cases; an airfoil outside the parent database |
| Confidence indicators | Spread of five networks; distance to the closest training airfoil | A learned confidence, reduced away from the training data by a Mahalanobis-distance term |

## V. Evaluation Protocol

Every accuracy figure in this paper is measured on airfoils that the network being scored did not see during training or early stopping, through the airfoil-grouped folds of Sec. IV.A. This section describes the metrics and the two baselines against which the learned models are judged, the threshold below which a difference between two models is treated as noise, and the effect of sections that appear in the corpus more than once. The one exception is the choice of hyperparameters, which was made on fold 0 and therefore used airfoils that are test airfoils in the other folds (Sec. IV.B).

### A. Metrics and Baselines

Errors are reported as the mean absolute error (MAE) of each coefficient over all out-of-fold points, with the drag coefficient returned to its original units. The root-mean-square error and the 99th percentile and maximum of the absolute error are recorded beside the MAE, because a single unbounded prediction can dominate an average, and a bounded but absurd one can hide in it.

Written out, the MAE of a coefficient over the N out-of-fold points is:

```math
\mathrm{MAE} = \frac{1}{N}\sum_{i=1}^{N}\left|\hat{y}_i - y_i\right|
```

where y\_i is the XFOIL label of point i and ŷ\_i is the prediction of the network that did not see its airfoil. For the drag coefficient, both are in original units.

Two baselines set the reference levels against which the learned models are judged. The first, referred to as the floor, predicts each point by the mean of the training airfoils' coefficients at the same Reynolds number and angle of attack, evaluated in each fold for each of the 205 combinations. It uses no geometry, so its error is the airfoil-to-airfoil spread of the coefficients at fixed flow conditions, which is the variation that the shape inputs must explain. The second, the linear baseline, adds to the floor a shift that is linear in the 18 shape parameters. It is thin-airfoil theory \[6\] in the form of a regression: the camber line is linear in the CST weights \[3\], and thin-airfoil theory makes the zero-lift angle and the moment about the aerodynamic center linear functionals of the camber line, so that to first order the lift polar of a section is the mean polar displaced by an amount linear in its weights. A learned model that does not improve on the linear baseline has captured no more than first-order theory. The baselines and the learned models are compared in Sec. VI.

### B. Threshold for a Significant Difference

A difference between two models is treated as real only if it exceeds a threshold fixed before any comparison was made. For the MAE in lift coefficient, the threshold was defined as the larger of 0.003 and twice the seed-to-seed standard deviation of a network's test error (its variation when the same network is retrained on the same data with different random seeds), and was recorded before the first five-fold result for a network existed. The standard deviation was measured by training the untuned network on fold 0 with five random seeds. It is 0.00132 on the first dataset and 0.00092 on the present one, so the lower limit of 0.003 applies in both cases. Because network training is bit-reproducible on the development hardware (Sec. VII), this variation reflects the dependence on the seed alone and not run-to-run jitter. The lower limit was set from the fold-to-fold standard deviation of the gradient-boosted model's MAE in lift coefficient on the first dataset, 0.0027, which measures how much one model's error moves with the airfoils that fall in each fold.

The threshold is conservative for paired comparisons. Two models scored on the same airfoils are affected almost equally by which airfoils fall in each fold, so most of that variation cancels when their errors are subtracted. The variation from retraining with a different seed does not cancel, but it is smaller: twice its standard deviation, 0.0018, lies below the threshold. Comparisons are therefore reported as the pooled difference together with the five per-fold differences: five differences of the same sign are informative even when each is small.

### C. Sections Present More Than Once

Grouping by name does not group shapes. The UIUC database \[4\] contains some sections under two names, for example nacam3 and m3, n642415 and naca642415, and sc20714 and nasasc2-0714, as well as many close variants. When two copies of one section fall in different folds, one is scored by a network trained on the other, and the held-out error is optimistic. This leak was not prevented in the partition and was measured afterwards instead. Nor were the copies removed from the corpus. A criterion based on shape alone would be admissible under the rule of Sec. II, but copies of one section often carry different labels (Sec. VIII.F), so keeping one copy would have meant choosing between labels, which is a selection by outcome. The shape distance between two airfoils is defined as the largest distance between their CST surfaces, upper or lower, anywhere along the chord, as a fraction of chord. Two thresholds are used. Below 0.002 chord, which is comparable to the digitization noise of the coordinate files (the median and 90th percentile of the CST fit residual are 0.0006 and 0.0016 chord), two airfoils are treated as the same section. Below 0.005 chord, about a one-percent change in thickness, they are treated as close relatives.

The original measurement computed the distance from the 16 surface weights alone. A recount that includes the leading-edge term, which is the form of the distance used by the final model (Sec. VIII), finds more pairs. Two fits of the same section can apportion the shape near the leading edge differently between the leading-edge weight and the first surface weights, so that their surfaces appear to differ when the leading-edge term is omitted: for a18 and a18sm, the distance is 0.0031 chord without it and 0.00075 chord with it. Table 5 gives the counts under both definitions, and the MAE in lift coefficient with the affected airfoils excluded from the score.

*Table 5 Airfoils, of 1,609, with a same-section twin or a close relative in another fold, and the MAE in lift coefficient of the out-of-fold predictions with those airfoils excluded. With all airfoils, the MAE is 0.0337.*

| Distance computed from | Same section in another fold (< 0.002 chord) | Lift MAE without them | Close relative in another fold (< 0.005 chord) | Lift MAE without them |
| --- | --- | --- | --- | --- |
| Surface weights only | 81 (5.0 %) | 0.0340 | 417 (25.9 %) | 0.0378 |
| Surface weights and leading-edge term | 128 (8.0 %) | 0.0343 | 580 (36.0 %) | 0.0394 |

Excluding the 128 airfoils that have a same-section twin in another fold raises the MAE in lift coefficient from 0.0337 to 0.0343, a fifth of the noise threshold, so the duplicate leak is negligible under either definition. Close relatives are a different matter. They are distinct sections, so their presence across folds is not a leak, but they define the scope of the reported accuracy: excluding the 580 airfoils that have a relative within 0.005 chord in another fold raises the MAE to 0.0394, 17 % above the value for the full corpus. The accuracy reported in Sec. VI therefore applies to sections that resemble the corpus; Sec. VIII quantifies how the error grows with distance from the training set.

The copies also give their shapes more weight in training, and the hyperparameters of Sec. IV.B were selected on the same data. That effect on the networks was not measured. In the next version of the dataset the labels are computed on the fitted shapes, so that copies of one section no longer disagree, and the copies are removed or kept in one fold before the folds are drawn (Sec. IX.B).

## VI. Results: Accuracy and Failure Modes

This section reports the accuracy of the final model against the baselines of Sec. V.A and the NeuralFoil reference, and then examines the sections on which it fails. All errors are out-of-fold MAEs over the same 295,326 points (Sec. IV.A), with the drag coefficient in original units.

### A. Model Hierarchy

Table 6 lists the models in order of increasing flexibility. Each model knows more than the one above it. The floor knows no geometry, the linear baseline knows the first-order effect of the shape, and the learned models capture the rest. The final model is the tuned network of Sec. IV.B.

*Table 6 Out-of-fold MAE of each model on identical points.* *Drag in original units. To four figures, the final model's MAE in lift coefficient is 0.0337.*

| Model | Lift MAE | Drag MAE | Moment MAE | Share of the floor's lift error removed |
| --- | --- | --- | --- | --- |
| Floor: mean polar at each Reynolds number and angle of attack | 0.195 | 0.00606 | 0.0414 | — |
| Linear baseline: floor plus a shift linear in the shape | 0.085 | 0.00592 | 0.0132 | 56 % |
| Gradient-boosted trees (LightGBM), untuned | 0.061 | 0.00330 | 0.0106 | 69 % |
| Neural network, untuned (3 layers of 256 units) | 0.040 | 0.00250 | 0.0054 | 80 % |
| Neural network, tuned (5 layers of 1,024 units): final model | 0.034 | 0.00191 | 0.0045 | 83 % |
| NeuralFoil large \[2\], reference | 0.033 | 0.00190 | 0.0049 | 83 % |

The linear baseline is the most informative entry. Thin-airfoil theory \[6\] gives the lift coefficient of a thin section in attached flow as

```math
c_l = 2\pi\left(\alpha - \alpha_{L0}\right), \qquad \alpha_{L0} = -\frac{1}{\pi}\int_{0}^{\pi}\frac{dz_c}{dx}\left(\cos\theta - 1\right)d\theta
```

where z\_c(x) is the camber line and x = (c/2)(1 − cos θ). The lift is linear in the angle of attack and, through the zero-lift angle α\_L0, linear in the camber line, which is in turn linear in the CST weights. The floor already carries the dependence on the angle of attack, which is the largest contributor to lift for almost any section. The linear baseline adds the camber term, and that alone removes 56 % of the floor's lift error and 68 % of its moment error. It removes only 2 % of the drag error, because drag is not a first-order function of the shape. The theory also predicts where it should fail. The linear baseline removes 66 % of the floor's lift error at Re = 1×10⁷ but only 31 % at 1×10⁵, where laminar separation bubbles dominate (Sec. III.C).

The gradient-boosted model captures mostly this first-order part. Its signed lift errors correlate with those of the linear baseline at 0.61, more than with those of any network (0.40–0.47), while the networks correlate with the linear baseline at only 0.37–0.43. Beyond the linear baseline, the gradient-boosted model removes a further 13 percentage points of the floor's lift error and the final model 26, about twice as many.

Against the noise threshold of Sec. V.B, the differences between the learned models are large. The untuned network improves on the gradient-boosted model by 34 % in lift, and the tuned network improves on the untuned one by a further 16 %. Table 7 gives the five per-fold differences. Every fold favors the network, by 6 to 8 thresholds for the untuned network and 7 to 10 for the tuned one. The gradient-boosted model was not tuned (Sec. IV.B), so the comparison between the two model classes rests on the first column.

*Table 7 Per-fold difference in lift MAE between each network and the gradient-boosted model, on identical airfoils. Negative values favor the network. The noise threshold is 0.003.*

| Fold | Untuned network minus gradient-boosted model | Tuned network minus gradient-boosted model |
| --- | --- | --- |
| 0 | −0.0215 | −0.0286 |
| 1 | −0.0230 | −0.0282 |
| 2 | −0.0195 | −0.0268 |
| 3 | −0.0213 | −0.0290 |
| 4 | −0.0176 | −0.0217 |

The errors of two networks are only partly shared. The signed lift errors of the untuned and tuned networks correlate at 0.68, so a substantial part of each network's error depends on its configuration and training. This is the part that averaging several networks removes (Sec. VIII.D).

In practical terms, a lift error of 0.034 corresponds to about 0.3° of angle of attack at a lift-curve slope of 0.11 per degree. This accuracy suits the selection of airfoil sections and preliminary estimates. The surrogate can also serve as the section model in approximate wing methods such as lifting-line theory, where many polars are needed quickly. It does not replace XFOIL where one polar must be known as precisely as XFOIL can compute it, and it inherits every limitation of XFOIL (Sec. III).

### B. Comparison with NeuralFoil

NeuralFoil \[2\] is a published neural-network surrogate of XFOIL whose inputs are the same 18 CST parameters used here, which makes it a direct reference. The present work was conceived before NeuralFoil was known to the author. Once found, it became the natural benchmark for the accuracy reached here. The final model matches it to within 2 % in lift and 1 % in drag, and is 9 % more accurate in moment (Table 6). Neither is better everywhere. The final model is more accurate at Re = 1×10⁶ and 3×10⁶, and beyond stall, where its lift error is 28 % lower. NeuralFoil is more accurate at 1×10⁵ and 3×10⁵.

The comparison is only for reference. NeuralFoil was trained on XFOIL solutions for synthetic shapes, each a weighted blend of three parent airfoils with a random scaling of thickness and a random perturbation of the CST parameters. The parents are drawn from a database of 2,174 sections, most of them from the UIUC database \[2\]. Most sections scored here are therefore likely among the parents, and the training shapes surround them closely, although they are not training shapes as such. The clearest sign is s9104 (Sec. VI.C). NeuralFoil's lift error on it is 0.07, against 0.55–1.19 for every model trained here, which indicates that its training data contain shapes close to this one, with similar XFOIL solutions. The tie therefore shows that a plain network trained on about 1,000 airfoils per fold reaches the accuracy of a published surrogate on this corpus. It does not show which of the two generalizes better to sections outside it.

### C. Failure Cases

The errors are not evenly spread. The four sections with the largest MAE in lift coefficient are s9104BTE (1.10), s9104 (0.77), fx62k153 (0.57), and goe440 (0.38), and the next lie near 0.25. Three of them fail for different reasons. Figure 4 shows their shapes, each against the CST fit that the networks receive and the closest airfoil in the training set.

![Shapes of fx62k153, goe531 and s9104 with their CST fits and closest training airfoils](../results/figs/m6/fig4_failure_cases.png)

*Fig. 4 The failure cases of Sec. VI.C: coordinate-file points (dots), the CST-18 fit that the networks receive (solid), and the CST fit of the closest training airfoil (dashed), with its shape distance. Equal scales on both axes. The thin line at zero is the chord line.*

**fx62k153: a rare but physical shape.** The linear baseline predicts this section well, with a lift MAE of 0.09, while every flexible model misses it by about 0.5: the gradient-boosted model by 0.49, the networks by 0.57–0.70, and NeuralFoil by 0.52. In the first analysis, the gradient-boosted model's polar was nearly parallel to XFOIL's but about 0.42 lower, as if most of the camber were missing. The representation is not at fault, since the CST fit reproduces the file to within 5×10⁻⁴ chord (Fig. 4a). The shape is unusual in its aft loading, with the lower surface rising above the chord line aft of 75 % chord. In thin-airfoil theory, camber near the trailing edge carries the largest weight in the zero-lift angle, so the linear baseline extrapolates correctly along exactly this direction. The flexible models see a combination of shape parameters that is rare in training and respond to it wrongly. The closest training airfoil, nlf1015, lies 0.007 chord away, close to the corpus median, so the distance indicator of Sec. VIII does not flag this case. Only 9 of the section's 205 points converged, all at Re = 1×10⁵, so its error rests on a single polar.

**goe531: a rare shape in a flow regime where XFOIL is questionable.** The section passes every screening criterion of Sec. II, but Fig. 4b shows that it is far from ordinary. It is a crescent with 14.7 % camber at mid-chord, defined by only 33 points, and it lies 0.057 chord from its closest training airfoil, among the four most isolated sections in the corpus. Its difficulty is concentrated in one polar. At Re = 1×10⁵ the XFOIL drag coefficient never falls below 0.135, the polar has no drag bucket, and only 28 of 41 points converged. This suggests a separated-flow solution outside the range of validity of XFOIL's boundary-layer method. The untuned network predicted drag coefficients up to 1.24 where this label gives 0.18. The tuned network reduced the maximum to 0.26, just above the largest drag coefficient in its training data, 0.25. Clipping predictions to the training range would bound such errors. The final model is nevertheless served without a clip, since a clip would hide the failures that the confidence indicators of Sec. VIII are meant to expose.

**s9104: labels that the models cannot reproduce.** s9104 and its blunt-trailing-edge variant s9104BTE have the largest errors of all. Their XFOIL labels change abruptly with Reynolds number. At Re = 1×10⁶ the lift coefficient of s9104 lies between 0.52 and 0.59, no point converged at 3×10⁶, and at 1×10⁷ it starts near 1.85 and rises to 2.8. Figure 4c shows why the models have no basis for predicting these values. With 14.6 % camber, s9104 is farther from the training set than all but one of the 1,609 airfoils, and s9104BTE, which shares its fold, is nearly as far. NeuralFoil, whose training shapes are blends of airfoils drawn mostly from the UIUC database \[2\], reproduces them with a lift error of 0.07. Whether the jump between 1×10⁶ and 1×10⁷ is a genuine change of flow regime on a section of this camber or a spurious solution cannot be decided from XFOIL alone. Following the rule of Sec. II, both sections remain in the training data and in the reported accuracy.

The fourth section, goe440, shows a related problem. For a section far from the training set (0.025 chord), the prediction itself is unstable, and its lift error has ranged from 0.11 to 0.74 across retrainings that changed only the validation split, one training airfoil, or the network configuration.

Two of the three cases, goe531 and s9104, are among the sections farthest from the training set, and the distance indicator of Sec. VIII flags them. The third, fx62k153, has a close neighbor and fails for a different reason: a flexible model can extrapolate wrongly even near the training data, along a direction in which first-order theory is reliable. Section IX returns to both.

## VII. Reproducibility and Deployment

Every number in this paper can be rebuilt from a clean copy of the repository. This section describes how the artifacts are versioned, the checks that establish that a rebuild reproduces the published results, with the tolerance of each, and the path from the trained networks to the deployed service (Fig. 5).

![Pipeline from coordinate files to the deployed model](../results/figs/m6/fig5_pipeline.png)

*Fig. 5 The pipeline. Boxes are the artifacts that each stage produces, filled according to where they are versioned. Arrows are the stages, labelled with the tool or file that drives them.*

### A. Versioned Artifacts

The pipeline produces a chain of artifacts, each derived from the one before it. The large or binary artifacts, namely the raw coordinate files, the processed data, and the trained networks, are versioned with DVC. Git tracks one small pointer file per folder that records a hash of its contents, and `dvc pull` fetches the files that match it from a remote store. The remaining anchors are tracked in git directly: the manifests, the fold file, the training configuration, the out-of-fold predictions of every model, and the code. Since November 2026 the default DVC remote is a public, read-only bucket, so a clone needs no credentials to retrieve the roughly 1,700 files (about 150 MB) on which the results depend.

Every training parameter, including the dataset version, the seed, the validation split, and the settings of each model, is read from a single configuration file, and the scripts hold no values of their own. Every training run is recorded in MLflow with its parameters, the commit, whether the working tree was clean, a hash of the dataset, the headline errors, and the training curve of each fold. The clean-tree flag was added after an audit found that the commit that trained the final model had not been recorded. The hash printed at training time would have named an earlier commit, in which the model's configuration did not yet exist. A commit hash without a clean-tree flag can point at code that cannot produce the result.

### B. Reproduction Checks

Two different thresholds apply to two different questions. Whether one model is better than another is decided against the noise threshold of Sec. V.B, 0.003 in lift coefficient. Whether a rebuild is the same pipeline is decided against the run-to-run variation of identical code, data, and seed, which is far smaller. The noise threshold would be much too loose for that purpose. Tuning improved the lift MAE by 0.0063, so a check at 0.003 would pass a silent regression half that size. The checks therefore compare predictions point by point rather than through averages, since an average can match while individual points move.

The tolerances follow from what each component guarantees. Network training is bit-reproducible on the development hardware, so a retrained network must reproduce its committed predictions exactly. LightGBM is not bit-reproducible from run to run, but its tree counts are stable and its MAE is reproduced to about 10⁻⁵. Networks trained on the GPU and evaluated on a CPU differ by up to 2.7×10⁻⁶ in lift coefficient, so the serving path, which runs on CPUs, is held to 10⁻⁵. Table 8 lists the checks.

*Table 8 Reproduction checks. Checks 1–10 are the data gates, run on the development machine before every merge and, on 24 November 2026, from a clone with no credentials: all 10 passed in 522 s. With check 4 corrected, all 10 passed again on 6 December 2026, in 591 s. Check 11 is run against every deployment.*

| Check | What it establishes | Tolerance |
| --- | --- | --- |
| 1. Dataset check | The pulled dataset is the published one: 295,326 converged points from 1,609 airfoils | Exact |
| 2. Dataset rebuild | The dataset is rebuilt identically from the pulled polars and shape parameters | Identical |
| 3. Fold file | The fold file matches the airfoils present in the polars | Exact |
| 4. Shape-parameter gate | The fitted parameters of NACA 0012 mean what NeuralFoil expects: its lift at α = 5° and Re = 1×10⁶ matches XFOIL's 0.5580 | 0.02 |
| 5. Linear baseline, retrained | It reproduces its committed predictions | 10⁻⁹ |
| 6. Final model, retrained on the GPU, all five folds | It reproduces its committed predictions | Exact |
| 7. Gradient-boosted model, retrained | The same tree count in all 15 models, and the same MAE | Counts exact, MAE 10⁻⁵ |
| 8. Pulled networks, reloaded | They reproduce the committed predictions without retraining | Exact |
| 9. Input range | The angle-of-attack and Reynolds-number grid of the dataset is the range that the serving path accepts | Exact |
| 10. Serving path from coordinate files | It rebuilds the same network inputs from each coordinate file and reproduces every committed prediction | Inputs exact, predictions 10⁻⁵ |
| 11. Running service against the package | The HTTP interface returns the package's polars for 25 airfoils | 10⁻⁵ |

In addition, 139 tests that need no data cover the quality-control measures, the fold file, the cross-validation protocol, the training path, the configuration, the round trip of a saved model, the serving package, the HTTP interface, and the web page. One of them checks that a network with no hidden layer reproduces the least-squares solution exactly, which validates the training loop independently of any result. GitHub Actions runs these tests and the linter on every push, with the CPU build of PyTorch. The data gates need a GPU and about 10 minutes, so they are run by hand. The exact tolerances hold on the development hardware. On another GPU, bit-for-bit reproduction is not expected, and the tolerance there has not been measured.

### C. Final Model and Its Deployment

The final model averages the five fold networks and returns their spread beside each prediction (Sec. VIII). The serving package exposes one function, `predict_polar`, which takes the coordinates of a section in any scale or rotation, a Reynolds number, and optionally the angles of attack. It normalizes the section, fits the 18 shape parameters, measures the angle of attack from the chord line and reports the rotation of the input file (Sec. III.D), evaluates the five networks, and returns the polar together with the spread and the diagnostics of the shape fit. Angles and Reynolds numbers outside the training grid are refused. An HTTP interface and a web page that draws the polar, the section, and the closest training airfoil call the same function in the same process, so both return the same numbers.

The package, the CPU build of PyTorch, and the five networks are built into one container image, 2.0 GB unpacked and 648 MB compressed, whose labels record the commit and the hash of the networks. A deployment script refuses uncommitted changes, builds the image, tags it with the commit, and deploys it to Google Cloud Run, so the live service always names the code it runs. The service runs on two virtual CPUs and 1 GiB of memory, with at most one instance, which sleeps when idle. Three limits bound its cost: a trial account that cannot be charged, a monthly spending cap of $5 on the service, and the single instance. The HTTP interface accepts 60 requests a minute from each address.

On the development machine, one polar of 41 angles takes the surrogate 10 ms on 16 CPU threads, 14 ms on 2, and 20 ms on 1, and it returns every angle. XFOIL, run as the dataset was built, takes 1.2 s (the median over 125 polars) and returns 85 % of the angles. At two threads the surrogate is therefore about 86 times faster. These are times for a single polar: XFOIL parallelizes across airfoils, and the networks process many inputs at once. On Cloud Run one polar takes about 100 ms of server time, and a visit after a quiet period waits about 30 s while the instance starts. Against the deployed service, check 11 reproduced the package's polars to within 1.5×10⁻⁸.

## VIII. Confidence in Individual Predictions

The errors reported in Sec. VI are averages over the corpus. A user of the surrogate also needs an indication of whether a particular prediction, for a particular section, is likely to be close to the XFOIL result. The final model reports two indicators with every prediction, both computed from the inputs alone: the spread of the five fold networks, and the distance from the input section to the closest airfoil in the training set. This section measures how well each indicator tracks the actual error, estimates the accuracy of the final ensemble average, which the protocol of Sec. V cannot measure directly, and identifies errors that neither indicator can detect.

### A. Confidence Indicators

The spread is the standard deviation of the five networks' predictions at each point, in population form. The distance is the shape distance of Sec. V.C between the CST fit of the input section and that of the closest training airfoil, with the leading-edge term included and the trailing-edge thickness excluded, so that blunt and sharp versions of one section count as one shape. The trailing-edge thickness reaches the networks as a separate input. Before the measurements reported here, neither indicator had been compared with error, and the web page that shows the predictions stated that neither was a claim about error.

Written out, the spread at a point is the standard deviation of the five predictions ŷ₁ to ŷ₅ about their mean ȳ:

```math
\sigma = \sqrt{\frac{1}{5}\sum_{k=1}^{5}\left(\hat{y}_k-\bar{y}\right)^{2}}
```

The distance between two sections A and B is the largest difference between their CST surfaces, where z\_s(x) is the upper or lower surface in units of chord, with the leading-edge term included and the trailing-edge thickness excluded:

```math
d(A,B) = \max_{s\in\{\mathrm{upper},\,\mathrm{lower}\}}\;\max_{0\le x\le 1}\left|z_s^{A}(x)-z_s^{B}(x)\right|
```

The distance reported for an input section A is the smallest value of d(A,B) over the training airfoils B.

### B. Measurement Design

The distance indicator is evaluated on the out-of-fold predictions of Sec. V: the MAE of each airfoil, from the network that did not see it, against the distance from that airfoil to the closest airfoil in the network's training split.

The spread and the ensemble average cannot be evaluated in this way. Every corpus airfoil was in the training set of four of the five final networks, so on a corpus airfoil the average largely recalls trained shapes and the spread is narrow. A nested experiment was therefore run. For each outer fold, four networks were trained, each without the outer fold and without one further fold, with the configuration, seed, and early-stopping rule of the final networks. All four were then scored on the outer fold, which none of them had seen. Their average stands in for the final ensemble on a new section, and their standard deviation for its spread. Each nested network is trained on three fifths of the airfoils rather than four fifths, so the experiment is conservative: a single nested network scores an MAE in lift coefficient of 0.0360 (0.0332–0.0397 across the 20 networks), 7 % above the 0.0337 of the final networks. A standard deviation over four networks also reads, on average, about 3 % narrower than one over five.

### C. Distance to the Closest Training Airfoil

Figure 6 shows the MAE in lift coefficient of each airfoil against its distance to the closest training airfoil. The median distance is 0.0063 chord, and 90 % of airfoils lie within 0.0119 chord. Error and distance are correlated, with Spearman rank correlations over airfoils of 0.52 for the lift coefficient, 0.37 for the logarithm of the drag coefficient, and 0.57 for the moment coefficient, and the relation has a threshold. Within 0.005 chord the MAE in lift coefficient is 0.023–0.026, two thirds to three quarters of the corpus value. Between 0.01 and 0.02 chord it is 0.052, 1.6 times the corpus value, and beyond 0.02 chord, where 26 airfoils lie, it is 0.144, 4.3 times. A distance beyond 0.01 chord, which applies to 18 % of the airfoils, is therefore a useful warning, and a distance beyond 0.02 chord a strong one. The closest interval is not the most accurate: it contains the same-section pairs, whose labels can disagree (Sec. VIII.F).

The Spearman rank correlation is the Pearson correlation of the ranks of two quantities. For the distance d\_j and the MAE e\_j of airfoil j, with R the rank among the airfoils and R̄ the mean rank:

```math
\rho_S = \frac{\sum_{j}\left(R(d_j)-\bar{R}_d\right)\left(R(e_j)-\bar{R}_e\right)}{\sqrt{\sum_{j}\left(R(d_j)-\bar{R}_d\right)^{2}\,\sum_{j}\left(R(e_j)-\bar{R}_e\right)^{2}}}
```

![Lift error per airfoil against distance to the closest training airfoil](../results/figs/m6/fig6_distance_error.png)

*Fig. 6 MAE in lift coefficient of each of the 1,609 airfoils, from the network that did not see it, against the distance to the closest airfoil in that network's training split. Horizontal bars: MAE pooled over all points of the airfoils* *in each distance interval (100, 417, 805, 261, and 26 airfoils). Open markers: the 15 airfoils with an identical copy in training (distance below 10⁻⁴ chord). The distance axis* *is linear below 10⁻⁴ chord and logarithmic above. Dashed line: the corpus MAE, 0.0337. The labelled pair is the rotated duplicate of Sec. III.D. Data: `results/m6_calibration_airfoils_v2.csv`.*

At the smallest distances the error does not vanish. For the 15 airfoils that have an identical copy in the training split, within 10⁻⁴ chord, the median MAE in lift coefficient is 0.012, about a third of the corpus value. This is the accuracy with which the network reproduces sections on which it was trained, so even a very small distance cannot promise a lower error.

### D. Ensemble Average

Table 9 compares the average of the four nested networks with the individual networks on the same unseen fold. The average reduces the MAE in lift coefficient from 0.0360, for a typical network, to 0.0296, by 18 %, and the gain in the other coefficients is 13–16 %. It also improves on the best of the four in every coefficient, by 10–15 %, although the best network can be identified only after scoring. The average can beat even the best network because the errors of the four networks differ in part, and averaging cancels the part in which they differ.

*Table 9 MAE of single nested networks and of their average on airfoils that none of them saw, pooled over the five outer folds. Typical: the mean over all 20 networks. Best and worst: selected per fold and per coefficient after scoring. Drag in original units.*

| Coefficient | Best network | Typical network | Worst network | Average of four | Average vs typical |
| --- | --- | --- | --- | --- | --- |
| Lift | 0.0348 | 0.0360 | 0.0371 | 0.0296 | −17.7 % |
| Drag | 0.00198 | 0.00204 | 0.00210 | 0.00178 | −12.8 % |
| Logarithm of drag | 0.0349 | 0.0358 | 0.0366 | 0.0308 | −14.1 % |
| Pitching moment | 0.00475 | 0.00491 | 0.00513 | 0.00414 | −15.7 % |

The final model averages five networks, each trained on more data than a nested network, so its error on a new section is probably below the single-network value of 0.0337 reported in Sec. VI, by a margin similar to that in Table 9. This is an inference since the final networks cannot be scored on corpus airfoils that none of them has seen.

The gain from averaging is concentrated where the networks interpolate. With airfoils grouped by distance as in Fig. 6 (for the average, the distance to any airfoil that its members could have seen), the average is 11–17 % more accurate than a single network of the final configuration within 0.01 chord, 6 % more accurate between 0.01 and 0.02 chord, and no more accurate beyond 0.02 chord (MAE 0.146 against 0.144, for 25 and 26 airfoils). The comparison favors the single network, which is trained on more data. Even so, it indicates that averaging removes the errors in which the networks differ, but not an extrapolation error that they share.

### E. Spread as an Error Band

The spread is a good guide to which predictions deviate most from XFOIL: the Spearman rank correlation between the spread and the error of the average in lift coefficient is 0.50 over individual points and 0.80 over airfoils. As a magnitude, however, it is too small. If the error of the average were normally distributed with a standard deviation equal to the spread, one spread and two spreads on either side of the prediction would contain the XFOIL value in 68 % and 95 % of cases, respectively. The measured fractions for the lift coefficient are 56 % and 81 % (Table 10). To contain the XFOIL value in 68 % of cases the spread must be multiplied by 1.36, and in 95 % of cases by 4.4. The distribution of the error relative to the spread has a heavy tail: its largest values are far larger than the spread indicates.

*Table 10 The spread of four nested networks against the error of their average, on airfoils that none of them saw. Factor: the multiple of the spread within which the XFOIL value falls in the stated fraction of cases.*

| Coefficient | Rank correlation, points | Rank correlation, airfoils | XFOIL value within ±1 spread | XFOIL value within ±2 spreads | Factor for 68 % | Factor for 95 % |
| --- | --- | --- | --- | --- | --- | --- |
| Lift | 0.50 | 0.80 | 56 % | 81 % | 1.36 | 4.44 |
| Logarithm of drag | 0.45 | 0.77 | 49 % | 75 % | 1.63 | 5.41 |
| Pitching moment | 0.51 | 0.84 | 52 % | 78 % | 1.51 | 4.69 |
| Normal error, standard deviation equal to the spread | — | — | 68 % | 95 % | 1.00 | 1.96 |

The shortfall is largest where the networks agree most closely. With the points divided into fifths by spread, the ratio of the mean error in lift coefficient to the mean spread falls from 1.8 in the fifth with the smallest spread to 1.2 in the fifth with the largest. For a normal error with a standard deviation equal to the spread, it would be 0.80. A narrow band therefore overstates the accuracy of a prediction more than a wide one does.

The web page of Sec. VII.C presents the two indicators in this way. Its band is the spread multiplied by the factor for each coefficient: 1.36 for the lift coefficient, 1.63 for the logarithm of the drag coefficient, and 1.51 for the moment coefficient. The band then contains the XFOIL value in roughly two cases in three, and the page describes it as a ranking, in which a wider band indicates a less reliable prediction. The page flags a distance beyond 0.01 chord as a warning and beyond 0.02 chord as a strong one. The factors were measured with four networks, whose spread reads about 3 % narrower than that of five (Sec. VIII.B), so the band of the final model is probably a conservative estimate. A band intended to contain the XFOIL value in 95 % of cases would require a factor of 4.4 for the lift coefficient and 5.4 for the logarithm of the drag coefficient.

### F. Errors That Neither Indicator Detects

Both indicators describe the relation between the input shape and the training shapes; neither can detect an error in a label. Among the 82 pairs of airfoils that lie within 0.002 chord of each other, the XFOIL lift coefficients at shared conditions differ by a median of 0.014, and in 17 pairs by more than the corpus MAE. The size of the disagreement tracks the out-of-fold error, with a rank correlation of 0.48. Three causes account for the largest disagreements. In 16 pairs the trailing-edge thickness differs by more than 0.001 chord (median difference in lift coefficient 0.028), and the shape distance to the closest training airfoil cannot show this, because it excludes trailing-edge thickness (Sec. VIII.A). In 9 pairs one coordinate file is much noisier than the other, with a CST fit residual more than three times larger (median difference 0.037): the CST fit smooths the noise away, XFOIL resolves it, and in all nine pairs the noisier file has the larger model error. The third cause is the angle-of-attack frame of Sec. III.D, of which sc1094r8 and sc1095r8 are the clearest instance. For sections of these kinds the distance correctly reports a near-identical training airfoil, while the error is large. The remedy lies in the labels (Sec. IX), not in the indicators.

## IX. Limitations and Future Work

### A. Limitations

**A surrogate of XFOIL, not of the flow.** Every label is an XFOIL solution at one configuration: 160 panel nodes, free transition with n\_crit = 9, and incompressible flow (Sec. III.A). The surrogate inherits the limitations of XFOIL, most clearly at low Reynolds number, where the lift polars oscillate (Sec. III.C), and in separated flow, where a converged solution may not be physical (Sec. VI.C). Its accuracy is stated relative to XFOIL and says nothing about agreement with experiment.

**The domain.** The final model covers single-element sections between 4 % and 30 % thickness, Reynolds numbers from 1×10⁵ to 1×10⁷, and angles of attack from −5° to 15°. The serving package refuses inputs outside this grid rather than extrapolating in the flow conditions. Within the grid, the accuracy applies to sections that resemble the corpus. The lift error grows beyond 0.01 chord from the closest training airfoil and reaches about four times the corpus value beyond 0.02 chord (Sec. VIII.C).

**Labels in the wrong frame.** About 30 coordinate files are rotated by more than 1° relative to their chord line. Their labels were computed in the frame of the file, while the shape inputs describe the section in the chord-line frame (Sec. III.D). The final model measures the angle of attack from the chord line for new inputs, but the training labels of those sections remain offset. Sections drawn twice can also carry different labels for one shape, through a different trailing-edge thickness or a noisier coordinate file (Sec. VIII.F).

**The confidence indicators.** The spread of the five networks orders predictions well but understates the error. It must be multiplied by 1.36 to contain the XFOIL value in 68 % of cases, and the largest errors are larger still (Sec. VIII.E). Neither the spread nor the distance can detect a wrong label.

**No clipping.** The final model returns its predictions as computed, even where they fall outside the range of the training data. This is deliberate. A clip would make the worst predictions look plausible, and the confidence indicators are meant to warn the user.

**The protocol and its reproduction.** The hyperparameters were selected without nesting (Sec. IV.B), and the gradient-boosted model was not tuned. The exact reproduction tolerances of Sec. VII.B hold on the development hardware only. The data gates need a GPU, so they are run by hand and not in continuous integration. The deployed service is a demonstration: it has no authentication, it limits each address to 60 requests a minute, and it takes about 30 s to start after a quiet period.

### B. Next Milestone: Labels Computed on the Fitted Shapes

The next milestone addresses the label problems of Sec. IX.A at their common source. XFOIL computed each label from the raw coordinate file, while the networks receive the CST fit of that file. Where the two differ, through a rotated file, coordinate noise, or a trailing edge that the fit represents differently, the label describes a shape that the network never sees. In the next version of the dataset, each section will be fitted with the 18 CST parameters, the angle of attack will be measured from its chord line, and XFOIL will be run on the fitted shape written back to coordinates. Inputs and labels then describe the same shape by construction, as in the data on which NeuralFoil was trained \[2\]. Sections that share one shape will be handled before the folds are redrawn, either by keeping one of each group or by keeping each group in one fold. Their distance will be measured on the full surface, including the trailing-edge thickness, since XFOIL will see it. The models will then be retrained and every result of this paper recomputed.

The change also alters what the surrogate represents. It becomes a surrogate of XFOIL applied to the CST-18 representation of each section, so for a poorly fitted file the label belongs to the fit rather than to the file. This trade is acceptable because the fits describe the sections closely: the median fit residual is 0.0006 chord and the 90th percentile 0.0016 chord. It does raise the importance of the screening criteria that ensure a fit represents a real section, such as the point-coverage screening criteria of Sec. II.C.

The rerun can check itself. Files that need no correction, with negligible rotation and a small fit residual, should reproduce their present labels to within about the spread of the panel study, a median of 0.0017 in lift coefficient. Rotated files should shift by about 0.11 in lift coefficient per degree of rotation. The files of sc1094r8 and sc1095r8 should give the same labels.

### C. Further Directions

The domain of the surrogate can be widened. In order of priority for its intended uses (Sec. VI.A), the extensions are a wider Reynolds-number range, compressibility through the Mach number as an input, a wider angle-of-attack range into and beyond stall, and the transition criterion n\_crit as an input, which would cover forced transition and other disturbance environments.

Two further ideas are worth trying. The first is to train the network on what remains after the linear baseline, rather than on the coefficients themselves. Far from the training data, the prediction would then fall back toward thin-airfoil theory instead of extrapolating freely, which is the failure seen on fx62k153 (Sec. VI.C). The second is to compute a few of the extreme sections, such as s9104, goe531, and fx79w660a, with a RANS solver, to establish whether the XFOIL labels for them are physical. s9104 is the clearest case. At α = −0.5°, the lowest angle at which XFOIL converged at Re = 1×10⁷, thin-airfoil theory gives a lift coefficient of 1.78 for a parabolic camber line of its height, 14.6 % of chord. The XFOIL label there is 1.85, while at Re = 1×10⁶ and the same angle it is 0.59. The labels at 1×10⁷ may therefore describe attached flow on an extreme section rather than a spurious solution, and those at 1×10⁶ separated flow.

## X. Conclusions

A surrogate of XFOIL was trained on polars computed for 1,625 sections of the UIUC database and evaluated on sections that it did not see. Its mean absolute error is 0.034 in lift coefficient, about 0.3° of angle of attack, 0.0019 in drag coefficient, and 0.0045 in moment coefficient, on par with NeuralFoil on the same sections. The final model, the average of five networks, returns a polar about 86 times faster than XFOIL on two CPU threads and is deployed as a web service. Every number in this paper is rebuilt from a clean copy of the repository with public data and checked against stated tolerances.

Four findings stand out.

1. The most consequential decision concerned the data. Airfoils were admitted or excluded by geometric screening criteria before XFOIL was run, never by whether it converged. Failures of the solver revealed defects in the coordinate files, and each defect became a criterion applied to every airfoil. The measured accuracy therefore describes the corpus, including the sections on which XFOIL struggles.
2. Thin-airfoil theory, written as a linear correction to a model that uses no geometry, removes 56 % of that model's lift error. The gradient-boosted trees learned mostly this first-order part, and the final network removes a further 26 percentage points, for 83 % in all.
3. The failures are of two kinds. Sections far from the training set, such as goe531 and s9104, are predicted poorly, and the distance to the closest training airfoil flags them. A rare but physical shape close to the training data, fx62k153, is predicted poorly by every flexible model while the linear baseline predicts it well. The distance does not flag that case.
4. The two confidence indicators carry information, with limits. A distance beyond 0.01 chord marks a lift error about 1.6 times the average, and beyond 0.02 chord about 4.3 times. The spread of the networks ranks predictions well, but it must be enlarged by a factor of 1.36 to contain the XFOIL value in 68 % of cases. Averaging four networks reduced the lift error by 18 % on unseen airfoils.

The remaining limit lies in the labels more than in the model. Copies of one section can carry different labels, through a rotated coordinate file, coordinate noise, or a different trailing-edge thickness. The next milestone removes these at their source by running XFOIL on the fitted shapes, so that the inputs and the labels describe the same geometry.

## Appendix: Reproducing the Results from a Clean Clone

The repository is at https://github.com/alejandro-lopez-ortega/airfoil-surrogate. Reproduction requires Python 3.14 managed by uv and DVC 3.x. The exact tolerances of Sec. VII.B require an NVIDIA GPU with CUDA. On a CPU the networks run, more slowly, and their predictions differ from the committed ones by up to about 3×10⁻⁶. XFOIL 6.99 is needed only to regenerate the polars.

The following commands fetch the data and the trained networks from the public DVC remote and run the checks of Table 8 (Sec. VII.B). The data gates take about 10 minutes on the development GPU.

```bash
git clone https://github.com/alejandro-lopez-ortega/airfoil-surrogate.git
cd airfoil-surrogate
uv sync
dvc pull                        # data and networks, about 150 MB
uv run pytest -m "not data"     # tests that need no data, under a minute
uv run pytest -m data           # the ten data gates
uv run scripts/check_serving.py models/mlp_tuned_v2 results/m3_oof_mlp_tuned_v2.parquet
```

The web page and the HTTP interface run locally from the same clone:

```bash
uv run uvicorn airfoil_surrogate.ui:app     # page at http://localhost:8000/, interface at /polar
```

The full pipeline, from the coordinate files to the comparison of models, is rebuilt as follows. The XFOIL sweeps take about 15 minutes on 20 threads, and the five-fold training of all models about seven minutes on the GPU.

```bash
uv run scripts/audit_uiuc.py                     # geometric measurements of every UIUC file
uv run scripts/build_manifest.py --manifest configs/airfoils_m2_v2.txt \
    --parent configs/airfoils_m2.txt --tag m2_v2  # the screening criteria and the manifest
uv run scripts/run_batch.py --airfoils configs/airfoils_m2.txt \
    --re 1e5 3e5 1e6 3e6 1e7 --workers 20 \
    --out data/processed/m2_polars_v1.csv        # XFOIL sweeps
uv run scripts/fit_cst.py                        # CST-18 shape parameters
uv run scripts/build_dataset.py                  # the dataset
uv run scripts/run_cv.py --model mlp_tuned --save-models   # likewise linear, gbm, mlp
uv run scripts/compare_models.py                 # the comparison of Table 6 (Sec. VI.A)
```

Every run of `run_cv.py` is recorded in a local MLflow store, which is rebuilt by rerunning. The fold file is committed and verified, not regenerated (`make_folds.py --check`).

## Acknowledgments

The author thanks Prof. Michael Selig of the UIUC Applied Aerodynamics Group for permission to redistribute the coordinate files of the UIUC Airfoil Coordinates Database with the repository, so that the pipeline can be reproduced. XFOIL, by Mark Drela and Harold Youngren, computed every label. The open-source AeroSandbox \[8, 9\] and NeuralFoil \[2\] libraries provided the CST fitting and the reference model.

This work is a personal project, carried out with an AI assistant (Anthropic's Claude) as a pair programmer and planner. The decisions are the author's: which data to keep and why, how to score the models, and what to trust. So are the observations that became rules, such as the gap that runs to the trailing edge. The author wrote the parser and keystroke sequence of the XFOIL driver, the training loop, the standardizer, and the linear baseline. The assistant wrote much of the surrounding code to the author's specifications, including the scaffolding, several of the screening and serving scripts, and their tests. It also suggested the tools for versioning and tracking, planned the work with the author, and helped draft this paper from the author's records and interviews. Every script was run on the author's machine, every number in this paper comes from those runs, and the project's lab notebook records who did what, session by session.

## References

\[1\] Drela, M., "XFOIL: An Analysis and Design System for Low Reynolds Number Airfoils," *Low Reynolds Number Aerodynamics*, edited by T. J. Mueller, Lecture Notes in Engineering, Vol. 54, Springer, Berlin, 1989, pp. 1–12.

\[2\] Sharpe, P. D., and Hansman, R. J., "NeuralFoil: An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning," arXiv:2503.16323, 2025. <https://doi.org/10.48550/arXiv.2503.16323>.

\[3\] Kulfan, B. M., "Universal Parametric Geometry Representation Method," *Journal of Aircraft*, Vol. 45, No. 1, 2008, pp. 142–158.

\[4\] Selig, M. S., "UIUC Airfoil Coordinates Database," UIUC Applied Aerodynamics Group, University of Illinois at Urbana-Champaign. URL: <https://m-selig.ae.illinois.edu/ads/coord_database.html> \[retrieved 17 August 2026\].

\[5\] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu, T.-Y., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree," *Advances in Neural Information Processing Systems 30*, 2017, pp. 3146–3154.

\[6\] Abbott, I. H., and von Doenhoff, A. E., *Theory of Wing Sections*, Dover, New York, 1959.

\[7\] Drela, M., and Youngren, H., "XFOIL 6.9 User Primer," Massachusetts Institute of Technology, Cambridge, MA, 2001.

\[8\] Sharpe, P. D., "AeroSandbox: A Differentiable Framework for Aircraft Design Optimization," M.S. Thesis, Department of Aeronautics and Astronautics, Massachusetts Institute of Technology, Cambridge, MA, 2021. https://hdl.handle.net/1721.1/140023.

\[9\] Sharpe, P. D., "Accelerating Practical Engineering Design Optimization with Computational Graph Transformations," Ph.D. Dissertation, Department of Aeronautics and Astronautics, Massachusetts Institute of Technology, Cambridge, MA, 2024. https://hdl.handle.net/1721.1/157809.
