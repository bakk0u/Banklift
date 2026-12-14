# Verification record · BankLift

## What ran

- Python 3.12.16 on Linux. A second isolated environment installed the exact core requirements from scratch and passed pip check. The rebuild used newly fetched Hillstrom and Criteo inputs. Both SHA-256 checks matched.
- The validation winners were Forest, setting 1, and CatBoost, setting 1. The primary difference reproduced as 0.10120709075533399 per 1,000. Its bootstrap endpoints were −0.7956912827190521 and 1.0250651108441593. Independent reproduction checks compare numerical outputs with explicit tolerances.
- The suite covers feature allowlists, disjoint splits, test totals, balance of assignment counts, validation selection, tie handling, calibration order, DR algebra, observed overlap, optimization feasibility, exhaustively enumerated small allocation problems, time ordering, invalid requests, telemetry and Streamlit interaction.
- Browser checks passed at widths 390 and 1380. The HTML has no runtime CDN dependency. The 14-page print build checked content clearance above every footer.
- Four simulated users, 15 seconds, 544 calls, no failures, median 26 ms, P95 52 ms. See ops/load_stats.csv. This evidence belongs to a single local run and is not a capacity guarantee.
- The independent PostgreSQL smoke test inserted and read an operation in a temporary loopback cluster and shut it down. No external service received profile data. The optional Evidently report is ops/drift.json.

## What was not demonstrated

No external deployment, hosted GitHub Actions job, Docker build, German customer study, observed incremental banking profit or production reliability claim. No part of the retail experiment establishes who would respond to a bank call. No systematic hyperparameter search used test labels. The history rule, adaptation replay, extra sensitivity checks and post hoc power calculation are exploratory.

## CV wording

Built a reproducible campaign evaluation pipeline spanning 41,188 bank records and a 64,000-customer randomized email trial. Achieved 1.84× historical subscriber lift at 10% capacity and quantified why a causal forest showed no clear advantage over CatBoost using paired bootstrap intervals.

## Naming update

The project and its published files use the name BankLift. The analysis plan's title was updated for this rename. Its experimental design and the reported results are unchanged. Git history preserves the original plan and digest.
