# Auditing an LLM-as-judge pipeline: the headline we almost shipped

Mike German

An LLM pipeline read about 128,000 PhD and master's theses and pulled out 54,761 sentences where a thesis's own method lost to a baseline or tied it. Grouping those sentences produced a clean headline: **881 baselines matched or beat new methods in 3 or more independent theses.**

That number was wrong in a specific, measurable way. This repo is the audit that found out how wrong, plus the small Python package I used to do it. The defensible claim at the end is about half the size of the headline, and one thing we wanted to test turned out to be untestable with the data we had.

Every verdict below comes from an LLM. The extraction, the judge and the readers are all models. I say where that matters.

## The short version

| | Number |
|---|---|
| Headline groups before the audit | 881 |
| Groups the judge upholds in both runs (upper bound) | 593 |
| Groups left after removing measured false yeses | about 410-455 (plausibly 284-525, probably at the low end) |
| A judge that said yes to everything would uphold | 854 |
| Can we test that baselines win more than chance? | No. We have no win/loss denominators |

## The pipeline

1. A first model extracted sentences from theses where the thesis's own method was compared to something else and lost or tied.
2. Sentences were grouped by baseline name (random forest, lasso, and so on). A group counted as "strong" if it appeared in 3 or more theses from different advisor lineages. That gave 881.
3. A per-item judge (gemini-4-argon) re-read up to 8 sentences per group and answered one question: does this sentence show the baseline matching or beating the thesis's own method on the main metric? A group was "upheld" if 3 or more independent theses got a yes and yes was at least 60% of decided items.

The audit starts at step 3.

## The audit, one step at a time

**1. Preregister the judge before using it.** The prompt, the verdict rule and the control thresholds went into git before the first judge call. The commits are 6 seconds apart (rule committed 23:02:24, first call 23:02:30). A threshold you set after seeing results is not a threshold.

**2. Score the judge on controls, with confidence intervals.** 175 control items: 24 positives (real baseline wins), method-wins items that must be refused, and swapped-evidence items that must be refused. The primary judge got 20 of 24 positives (83.3%, Wilson 95% CI 64.1-93.3%) and refused 24 of 24 and 127 of 127 on the negatives. It passed, but the lower bound of 64% is under the 80% bar, so the pass rests on 24 items. I report it as marginal. I chose this judge as the best of three on those same 24 positives, which is a problem. Two GPT judges (gpt-5.5 at 75.0%, gpt-5.6-terra at 50.0%) scored lower on them and I did not use them. The 75.0% model (18 of 24) cannot be told apart from the 20 of 24 judge (Fisher exact p = 0.72). The 50.0% model does differ (p = 0.03). Picking the highest yes rate on positives also tends to pick the most lenient judge, which is one plain explanation for what step 4 found. The second run is the same model on a fresh sample, and I labelled it that way.

**3. Measure test-retest, and read the number honestly.** Group verdicts between the two runs agree at kappa 0.791, which looks great. But the two samples share 2,659 of 3,915 items (68%), so run 2 mostly re-read the same sentences. On those shared items kappa is 0.829. That is repeatability of one model, not replication. On the 1,256 items per run that do not overlap, group-level kappa is 0.891, but on only 534 groups and far thinner evidence.

**4. Mine hard negatives the easy controls hid.** None of the 175 control items drew a false yes. That sounded reassuring and was not. I pulled 248 candidate items from the real data by text rules only (never by a verdict) and had two fresh readers, with no tools, no project context and no judge verdicts, label them blind. 73 were confirmed as items that should be refused: secondary metrics like runtime, the thesis's own tool, control conditions, garbled numbers. The judge refused only **26 of 73 (35.6%, CI 25.6-47.1%)**. It is lenient, not strict. A corrected prompt (neutral opening, main metric only) refused 52 of 73 (71.2%), still under the 80% bar, so I report it as a sensitivity and not a replacement.

**5. Check a random sample of yeses, then push the error rate into the headline.** The same two readers checked 60 random items the judge had said yes to. Both rejected 7 (11.7%, CI 5.8-22.2%). One reader rejected 9 (15.0%, CI 8.1-26.1%). Most were comparisons among tools the thesis only benchmarks, with no method of its own in the comparison, plus a few runtime-only wins. I flipped judge-yes items to no at those rates, in both runs at once (the same bad sentence is bad twice), and recounted the groups. At 11.7%, 453 groups survive (interval 434-471). At 15.0%, 413 (391-430). At the ends of the confidence intervals the range runs from 284 to 524. The 284 comes from the single reader whose rate was 15.0%, and the union rate was not reported. The headline became **593 as an upper bound, about 410-455 as the central estimate, plausibly 284-525, and probably at the low end.** The model assumes false yeses fall at random across groups. They don't. They cluster in machine-learning groups, so the true loss is probably larger.

**6. Build a null, validate it on planted structure first, then say what it can't do.** The question was whether "appears in 3+ independent theses" beats what label popularity alone would produce. The obvious null shuffles labels over rows. That is invalid here: a thesis with several rows under one label gets those rows scattered across many theses, which inflates the number of labels that look widespread. On synthetic data with 60 planted multi-lab labels, the row shuffle returned 265 strong groups against 124 real, so it fails. The block-permutation null keeps each thesis's repeat profile and each label's frequency, and returns 112 against 124, so it passes. It also stayed inside its band on a fully shuffled copy of the real corpus.

Then the part I want a reader to notice. On real data the block null returned 896.8 against a real 881. That looks like "no excess survives." It isn't a finding. Because the null keeps each label's thesis count, the number of labels with 3+ theses is fixed at 897 by construction, so the null cannot return anything else. All it shows is that real advisor independence sits 16 groups below that ceiling. On a stricter independence rule the null does find an excess (547 real against 481), and an unregistered, post hoc null that holds each label's count of named theses fixed gives 589. I left that open on purpose.

## What I will and won't claim

- **Will claim:** the sentences say what the pipeline says they say, for roughly 410-455 groups, after correcting for a measured false-yes rate. The judge's controls were too easy, and the audit caught that.
- **Won't claim:** that baselines usually win. Popular baselines appear in more theses, so they collect more "lost to" sentences whatever their true win rate. A count of losses with no count of wins can't separate the two. No test of excess over popularity is possible without win/loss denominators, and I say so rather than ship a p-value.
- **Not measured:** false noes (real wins the judge refused). The correction only moves counts down. No person read the extracted sentences or checked any verdict. The readers are two model sessions, so there is no human validation and no cross-family replication of the group verdicts. The 24 positive controls were picked by the AI session that wrote the prompt, not by a person, and the judge was chosen from three on those same 24 items.

## What I'd do with denominators next

1. For each baseline, count the comparisons it won and the comparisons it lost, across the whole corpus, not just the sentences where it won.
2. Test win rate per baseline against a base rate, with a binomial or beta-binomial model that handles small counts. Then "beats new methods more than chance" becomes a real question with an answer.
3. Fix the remaining judge failure (comparisons among tools the thesis only benchmarks have no own method), test it on a fresh hard-negative set, and rerun.
4. Have a person read the top 60 survivors and 60 random judge-no items to get a false-no rate and a human check on the model readers.
5. Register the coverage-stratified null before running it, to settle the open independence result.

## How to reuse this on your own LLM-judge pipeline

- [ ] Commit the judge prompt, verdict rule and pass thresholds before the first call. Keep the timestamps.
- [ ] Build positive and negative controls. Report each with a Wilson interval and check the lower bound, not just the point estimate.
- [ ] Add hard negatives drawn blind from the real data. Easy controls hide leniency.
- [ ] Have fresh readers (no tools, no context, no judge verdicts) check a random sample of the judge's yeses. Report the false-yes rate with an interval.
- [ ] Push that rate through to your headline count, and report the range, not one number.
- [ ] Measure test-retest and replication separately. Check how many items the runs share.
- [ ] Try a second judge from another model family. Don't choose among judges on the same items you use to certify the winner, and say whether a gap between them is distinguishable from chance.
- [ ] Ask what an all-yes judge would score on your headline.
- [ ] Validate any null on planted structure before reading its real result. Ask what the null is able to return at all.
- [ ] Write down what the data can't test, and don't ship a test it can't support.

## What's in the repo

- `judgeaudit/`: the reusable pieces, standard library only. `wilson_ci`, `cohen_kappa`, `score_controls`, `flip_adjust` and `flip_range`, `block_permutation_null`, `planted_structure_check`.
- `examples/demo.py`: runs in under a second on synthetic data, no credentials. Plants structure, shows the row-shuffle null overstating and the block null passing, and runs the Wilson, kappa and flip calculations on toy numbers.
- `tests/`: pytest, including a known-answer Wilson interval and the planted-structure check.
- `atlas/`: 19 example sentences with links to the source theses (`exemplars.csv`, `index.html`), one per baseline. Each row is a model summary, not a quote, and has not been checked word for word. Links were checked one at a time at human pace (27 of 28 resolved in the first pass, and one that kept returning a server error was dropped). Eight rows that were ties, benchmark-only comparisons or secondary-metric wins were later removed. They are examples, not evidence that baselines usually win.
- `data/summary.json`: every number above with its source.

```
python3 examples/demo.py
python3 -m venv .venv && .venv/bin/pip install pytest && .venv/bin/python -m pytest tests
```

The package is a clean rewrite of the audit scripts. Only the standard library is needed.

## License and sources

Code is MIT (see `LICENSE`). The sentences in `atlas/` are model summaries of short passages in publicly posted theses, shown with a link to the source for commentary and verification. They remain the property of their authors. If you are an author and want an excerpt removed, open an issue and it will be removed.
