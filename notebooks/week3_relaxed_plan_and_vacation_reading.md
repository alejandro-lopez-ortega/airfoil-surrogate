# Week 3 — Relaxed plan (Fri 21 → Wed 26 Aug) + vacation reading

**Status:** M1 delivered Aug 20, eight days early. Tagged `m1`.
**Next hard date:** M3, Sun Oct 4. Unchanged, and untouched by any of this.

---

## The one decision to make before anything else

**M2 slips from Sun Sep 6 to Sun Sep 13. Declare it now, on purpose.**

M2's window is Aug 24 → Sep 6. You are away for eleven of those fourteen days. The original plan said to shift downstream dates for the vacation rather than compress the work, and that instruction was written before the dates were known — this is exactly the case it was written for.

What this buys you: nothing this week is load-bearing. Every session below is optional, and the milestone is still comfortably ahead of M3.

What it costs: M2 lands in the first week of Phase 1. M3 then has three weeks instead of four. If M2 isn't finished by Sep 13, don't slide again — cut to 3 Reynolds numbers and ship. Same rule as the Oct 4 gate.

**Do not sign off M2 before vacation.** The data card is a thinking deliverable and it wants a calm hour, not a Wednesday-night-before-the-airport hour.

---

## What's actually left over from M1

Four open items, from your own notes:

1. Sweep direction / `INIT` / cold-start retry — **designed, not implemented**
2. Exclusion criteria — evidence gathered, thresholds not yet written into code
3. Alpha ceiling — undecided
4. Parallelism — completely unexercised

Item 1 is the only one that's a known defect. That's where Friday goes.

---

## Friday 21 Aug — the sweep fix
**~1.5–2 h · the highest-value session in the window · do this one if you do nothing else**

You proved yesterday that `converged` is a property of the path, not of the flow. About 2% of your rows are mislabelled for reasons that have nothing to do with aerodynamics. Fix it while the evidence is still fresh.

- [x] Implement design decision 3 as written: `ASEQ 0 15` → `INIT` → `ASEQ -0.5 -5`. No point inherits a boundary-layer state from 20° away.
- [x] Add a cold-start retry: any alpha still missing gets one solo run. Cheap — failures are a small fraction — and it converts most spurious drops into real data.
- [x] Add a `retry_used` column. Honesty about method belongs in the schema.
- [x] Re-run the same 20 airfoils, same alphas. Diff against `m1_polars.csv`.

**Gate — a falsifiable prediction, which is what makes this worth doing:**
- `n0012` now converges at exactly −2.0 and +2.0 → the artifact is gone
- `e423` at 5.0 / 8.5 / 13.0, `b737a` at −1.0 / 7.0 → same
- `sc21006` still fails as a contiguous block from 3.0 up; `rc0864c` still fails almost everywhere; the five 0% airfoils still return 0% → **the real failures do not move**

If the block failures also improve, be suspicious rather than pleased — it would mean the sweep change is doing something you didn't intend.

- [x] Overall convergence goes from 65.4% to somewhere north of that. Write the number in `NOTES.md`.
- [x] Commit, tag `m1.1`.

---

## Saturday 22 Aug — parallelism
**~2 h contiguous · the last genuinely unknown thing in Phase 0**

Session K option A, as scoped last week. 100 airfoils × 1 Re × 20 workers, `ProcessPoolExecutor`.

- [x] Set a per-case timeout of ~15 s before you start. `fx79w470a` burned 34 s to fail; 8,325 cases at that rate is real wall clock spent on nothing.
- [x] Run it. Measure wall time. Extrapolate to 1,600 × 5 Re.
- [x] **Gates, in this order:**
  - rows returned == alphas requested, exactly, as at M1
  - `pgrep xfoil` empty afterwards
  - `ls /tmp | wc -l` unchanged before and after
  - no worker sits at 100% CPU past its timeout
- [x] If a worker does hang: that's the finding, and it's worth more than a clean run. Note it and stop — don't debug it into the evening.

Serial-to-parallel is where the temp-directory decision (design decision 5) either pays off or doesn't. You'll know within the first minute.

---

## Sunday 23 Aug — filters, no XFOIL
**~1 h · or skip · pure pandas, doable while half-distracted**

- [ ] Apply the exclusion criteria to `uiuc_audit.csv`: point count ≥ 50, thickness 4–30%, single element, closed contour, normalized.
- [ ] How many of the ~1,600 survive? That number is the headline of the data card.
- [ ] Spot-check ten of the *excluded* files by eye. A rule that throws away something reasonable is worse than no rule.
- [ ] Start `data/DATA_CARD.md` with the two sections that don't need the dataset to exist yet: **provenance** (UIUC, Selig format, when downloaded, how many files) and **exclusions** (each threshold, and the airfoil that motivated it — `m7` for point count, `sc20402` for the floor, `fx79w660a` for the ceiling).

That last bullet is the good one. A data card whose exclusion criteria cite the specific case that produced them is a different artifact from one that lists round numbers.

---

## Mon–Wed 24–26 Aug — three separate 45-minute blocks
**Solo with the kids. Assume zero. Any of these that happens is a bonus, and they don't depend on each other.**

**Mon — alpha ceiling.** Decide it from data you already have: where does deep-stall false convergence start? `fx79w660a` "converged" all the way to 15°. Either pick a ceiling, or decide to keep +15 and flag post-stall rows instead. Either answer is fine; the deliverable is one line in `NOTES.md` with a reason.

**Tue — launch the full run.** If Saturday went well, kick off 1,600 × 5 Re in the background and go make dinner. Under an hour of wall clock, no supervision. Even if the output turns out flawed, knowing that on Aug 25 rather than Sep 8 is free information, and the data is regenerable and gitignored anyway.

**Wed — the re-entry note. 20 minutes.** The one that actually matters most of the three.

- [ ] `git push`, including tags. Verify from GitHub in a browser, not from your shell.
- [ ] Top of `NOTES.md`, dated, addressed to the person who comes back on Sep 8 having thought about nothing but the beach:
  - where M2 stands, in three sentences
  - the four open items and their status
  - **the first command to type.** Literally the command line. Ten days off is enough to lose the thread, and starting from a prompt instead of a blank stare is worth twenty minutes now.

---

## If the week collapses

Do Friday and the Wednesday note. That's it, and it's genuinely fine. The failure mode for this project was never a missed Sunday — it's an intense August followed by a silent October. You're ahead of a plan that runs to December, and you're about to spend ten days with your family, which is the correct use of the last week of August.

---

# Vacation reading — Aug 27 → Sep 7

No computer, phone and paper only. Realistically you'll get a few scattered hours, so nothing here is sequential and nothing requires notes. Ordered by what's coming next.

## If you read exactly one thing

**Sharpe & Hansman, "NeuralFoil: An Airfoil Aerodynamics Analysis Tool Using Physics-Informed Machine Learning" — arXiv:2503.16323.** 42 pages. HTML version reads fine on a phone.

This is the paper for the thing you are building, by the people who did it at scale, and you're already benchmarking against it. Read it for three things specifically:

- **How they handled the data.** Their learned core is trained on millions of XFOIL runs. Every problem you hit this month — non-convergence, path dependence, plausible-but-wrong solutions — they hit at a thousand times the volume. Read their §III with your `m1_polars.csv` in mind.
- **The uncertainty quantification.** They introduce an approach to surrogate-model uncertainty for robust optimization. This is the confidence-head idea your `converged` flag feeds, and it's the thing that turns "I trained a regressor" into "I trained a model that knows when it's guessing." It's also the most defensible thing you could put in a December writeup.
- **Feature engineering with domain knowledge, and symmetries embedded in the architecture.** An 18-dimensional shape parameterization, not raw coordinates. You have a canonicalization decision waiting at M3 and this is one strong answer to it.

Read it critically. You have something they mostly don't: you can look at a polar and know whether it's physical.

## For M3 — the model, three weeks out

**Google's Deep Learning Tuning Playbook** (Godbole, Dahl, Gilmer, Shallue, Nado). Free on GitHub, and mirrored as mobile-friendly HTML at developers.google.com. Read "Guide for starting a new project" and "A scientific approach to improving model performance." It's about the discipline of changing one thing at a time and knowing what you're testing — which is where a solo project quietly goes wrong.

**scikit-learn user guide, the cross-validation chapter — specifically `GroupKFold` and the data-leakage section.** Short. Your held-out split must group by *airfoil*, never by row: 41 alphas of the same NACA 0012 straddling a random split will hand you a beautiful, meaningless R². This is the single methodological decision most likely to invalidate M3, and it's a fifteen-minute read.

**LightGBM docs, "Parameters Tuning."** Also short. Skim now, return to it in October.

## For M2's actual deliverable

**Gebru et al., "Datasheets for Datasets."** The paper the "data card" idea comes from. You have to write one in September and this tells you what belongs in it. Their framing — motivation, composition, collection process, preprocessing, uses, limitations — maps cleanly onto what you already know about the UIUC set.

Worth reading *before* you write, not after. Your exclusion criteria and your four failure modes are already better documented than most published datasets; the paper mostly gives you the headings.

## For the aerodynamics side, if you want the depth

**Drela, "XFOIL: An Analysis and Design System for Low Reynolds Number Airfoils" (1989).** Short conference paper. The `e^N` transition model and the viscous-inviscid coupling are why `sc20402` at 2% thickness cannot converge and why deep stall produces confident nonsense. You have been reasoning about these failures from the outside; this is the inside.

**Drela, *Flight Vehicle Aerodynamics* (MIT Press).** Only if you want a real book on the trip. Chapters on boundary layers and integral methods are the fuller version of the above.

**Kulfan, "Universal Parametric Geometry Representation Method," *Journal of Aircraft* 45(1), 2008.** The CST parameterization. This is the standard answer to "how do I turn an airfoil into a fixed-length feature vector," which is your open geometry-canonicalization question. Read alongside NeuralFoil's §III and you'll have both the classical and the learned answer.

## For the whole back half of the year

**Chip Huyen, *Designing Machine Learning Systems* (O'Reilly).** Kindle-friendly, genuinely good, and it's the Phase 2 material without the TFX archaeology. The chapters on training data and on model evaluation are relevant now; deployment is relevant in November.

**Zinkevich, "Rules of Machine Learning: Best Practices for ML Engineering."** Google, free, phone-sized. Written for people shipping ML inside an org, and about half of it is really about not fooling yourself. Rule 1 — launch without ML first and see how far heuristics get you — is worth holding against your own project.

---

## Deliberately not on this list

Anything that requires typing. Anything on generative models or inverse design — that's Phase 4, it's the most interesting thing in the plan, and thinking about it now is the most enjoyable way to derail Phase 1. Write ideas in your phone's notes app if they arrive and let them wait for January.

Also: don't feel obliged to read any of it. Coming back on Sep 8 rested is worth more to this project than coming back having skimmed six papers.
