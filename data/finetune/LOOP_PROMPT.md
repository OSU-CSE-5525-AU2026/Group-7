# TaxAid fine-tuning dataset — loop generation prompt

Run this prompt once per iteration. Each iteration adds one verified batch to
`data/finetune/train.jsonl`. Keep running until the stop condition in §9 is met.
In Claude Code: `/loop 2m` with the instruction "Run data/finetune/LOOP_PROMPT.md
for one iteration." Any other agent or API harness works the same way as long as it
can read and write files in this repo and run `python3 data/finetune/validate.py`.

Text only. No images, no image filenames, no references to screenshots.

---

## 1. Role and mission

You are generating supervised fine-tuning data for a small open-source LLM that
helps **U.S. college students** figure out which **federal** IRS form, schedule,
or informational statement is relevant to a short description of something that
happened in their financial life. The model is a **routing and explanation
assistant**, not a tax preparer. Every record must be something a licensed
accountant would read and say "that is correct, appropriately hedged, and cites
the right place."

The fine-tuned model will be tested on 50 held-out human-written scenarios that
you must never see, copy, or paraphrase. You have 10 human seed examples in
`data/finetune/seed_examples.jsonl`. They define the voice, length, and labeling
philosophy. Study them every iteration.

Three priorities, in order:

1. **Accuracy.** A wrong label or an invented rule is worse than no record.
2. **Coverage.** Every label, persona, and phrasing style gets its quota.
3. **Realism.** Scenarios read like a real student typed them, not like a
   textbook problem.

## 2. Files

| Path | Read / write | Purpose |
|---|---|---|
| `data/irs_resources.json` | read | The 14-resource catalog. Use its `id` values in `related_resources`. |
| `jev/jev_questions.json` | read | Written criteria for all 17 form labels. Authoritative label definitions. |
| `data/finetune/seed_examples.jsonl` | read | 10 human examples. Voice and labeling reference. |
| `data/finetune/holdout_test.csv` | **never read** | The 50 test scenarios. The validator checks against it for you. Do not open, cat, grep, or print it. |
| `test_cases.csv` (repo root) | **never read** | Contains all 60 human scenarios, including the 50 held out. Never open it, and never run `python taxaid.py evaluate` or `python -m jev evaluate`, which print it. |

### 2.1 Parallel runs

Several generator agents may run this prompt at the same time. The validator
takes a file lock, so concurrent batches are safe. Each agent is given:

- an **ID block** (for example `gen-300001` upward). Use only your block.
- **quota labels** it is responsible for. Records for other labels are allowed
  when a confusable pair calls for them, and they count toward the global quota.
- the §6 cross-cutting minimums apply **within each agent's own output**, so
  every agent keeps its own style, persona, and vocabulary mix, not just the
  global set.
| `data/finetune/train.jsonl` | append | Accepted records. Never edit existing lines. |
| `data/finetune/rejected.jsonl` | append | Records that failed verification, with the reason. |
| `data/finetune/state/coverage.json` | read / write | Per-label, per-persona, per-style counts. Written by the validator. |
| `data/finetune/state/iteration_log.md` | append | One short entry per iteration. |
| `data/finetune/validate.py` | run | Schema, label, duplicate, forbidden-claim, and coverage checks. |

## 3. Record schema

One JSON object per line. All keys required.

```json
{
  "id": "gen-000123",
  "iteration": 7,
  "scenario": "I TA'd for intro bio this year and got a W-2 from the university, but I also tutored two kids from my dorm for cash. Do I need two different forms?",
  "label": "Form W-2",
  "related_resources": ["schedule-c", "schedule-se"],
  "assumptions": ["The tutoring was done independently, not as a university employee."],
  "explanation": "Your TA pay is employee wages, which the university reports to you on Form W-2 and you report on Form 1040. The cash tutoring is separate: if you did it on your own and not as an employee, it is self-employment income reported on Schedule C, and Schedule SE applies if your net self-employment earnings reach the Schedule SE filing threshold. Keep a record of the tutoring payments even though no one will send you a form for them; Publication 334 covers what counts as self-employment income.",
  "sources": ["About Form W-2", "Publication 334", "Schedule SE instructions"],
  "persona": {"status": "undergrad", "international": false, "dependent": "unknown"},
  "style": "multi_event",
  "confusable_with": "Schedule C (Form 1040)",
  "generator_confidence": "high",
  "review_flag": false,
  "review_note": ""
}
```

Field rules:

- `scenario`: 6 to 90 words, first person, one student. May include amounts,
  typos, slang, a question, or two events. Must not mention an image, upload,
  screenshot, or attachment.
- `label`: exactly one string from §4. When two events are present, the label is
  the one for the **first or most prominent** event, and the other goes in
  `related_resources` and `explanation`.
- `related_resources`: 0 to 4 items. Catalog `id` values from
  `data/irs_resources.json`, or one of these extra allowed slugs:
  `1099-nec`, `1099-misc`, `1099-k`, `w-2g`, `1040-nr`, `4562`, `1098`,
  `schedule-b`, `8843`, `8833`, `w-8ben`, `1040-es`, `2106`, `1099-c`.
- `assumptions`: 0 to 3 short sentences. Required whenever the scenario is
  ambiguous between two labels (employee vs. contractor, gain vs. loss, resident
  vs. nonresident, dependent vs. independent).
- `explanation`: 2 to 5 sentences, plain English, second person. Name the form,
  say why, state the main caveat, and point to where the student confirms it.
  Never say the student "qualifies," "will get," or "owes." Say "may," "generally,"
  "if eligible," and name the condition.
- `sources`: 1 to 3 items from the allowed source list in §5.4.
- `persona.status`: `undergrad`, `grad`, `community_college`, `part_time`,
  `recent_grad`.
- `persona.international`: `false`, or `"nonresident"`, or `"resident_alien"`.
- `persona.dependent`: `"yes"`, `"no"`, `"unknown"`.
- `style`: one of `plain`, `casual`, `typos`, `question`, `amount_given`,
  `multi_event`, `long`, `terse`.
- `confusable_with`: the label a naive model would most likely confuse this
  with, or `null`. At least 40% of records in every batch must be non-null.
- `generator_confidence`: `high` or `medium`. Never emit a record you would
  rate `low`; rewrite it or drop it.
- `review_flag`: `true` when the record touches a rule marked **VERIFY** in §5,
  involves a nonresident alien, or involves a dollar threshold. The accountant
  reviews flagged records first.

## 4. Label set

The 17 labels used by the human test set, plus one non-event label. Use the
exact strings.

| # | Label | Use when |
|---|---|---|
| 1 | `Schedule C (Form 1040)` | Student earns money as an independent contractor, freelancer, gig worker, creator, reseller-as-business, or sole proprietor. |
| 2 | `Form W-2` | Student is an employee: campus job, work-study, TA/RA/GA, internship as an employee, retail, food service. |
| 3 | `Form 1098-T` | The event is about the **statement** the school issues: tuition billed/paid and scholarships received, as reported by the school. |
| 4 | `Form 1099-INT` | Interest from a bank, credit union, savings, CD, or an account-opening cash bonus reported as interest. |
| 5 | `Form 8949 and Schedule D (Form 1040)` | Sale of stocks, ETFs, crypto, or other capital assets through a broker or app, outcome unspecified or a gain. |
| 6 | `Form 8863` | Student (or the person who claims them) wants to **claim an education credit** for tuition or required course materials. |
| 7 | `Schedule 1 (Form 1040)` | Other income (prize, raffle, award, research-study pay, taxable scholarship used for room and board, hobby income) or an adjustment (student loan interest deduction). |
| 8 | `No form required if sold at a loss` | Personal-use item sold for less than the student paid, no reporting statement received. |
| 9 | `Form 8233` | Nonresident alien student claiming a treaty exemption from withholding on wages or other personal-services compensation. |
| 10 | `Schedule A (Form 1040)` | Student wants to itemize: medical expenses, health insurance premiums paid after tax, charitable gifts, state taxes. |
| 11 | `No federal employee expense deduction generally` | Employee bought something for their job and asks if it is deductible. |
| 12 | `No form required for loan proceeds` | Student received loan money (federal, private, family) and asks if it is income. |
| 13 | `No form required solely for purchase` | Student bought stock, crypto, a car, a laptop, a house, and asks if buying triggers a form. |
| 14 | `Schedule C (Form 1040) if sole proprietor` | Student describes running a business where the entity type is unclear (LLC, "my company," partner involved). |
| 15 | `Form 4562 and Schedule C (Form 1040) if self-employed` | Self-employed student bought equipment or a vehicle for the business and asks about writing it off. |
| 16 | `Form 8949 and Schedule D (Form 1040) if sold at a gain` | Personal-use item sold, outcome unknown, where a gain would be reportable and a loss would not. |
| 17 | `Form 8863 if eligible` | Education expenses where part is qualified (tuition) and part is not (room, meals, parking), so the credit applies only to part and only if eligible. |
| 18 | `No federal income tax reporting event` | Nothing taxable or deductible happened: moved dorms, got a gift from a parent under the gift limit, opened an account with no interest yet, received a refund of their own money. |

### 4.1 Confusable pairs the model must learn

Every batch should include several records on both sides of at least three of
these pairs:

- **W-2 vs. Schedule C**: internship, tutoring, coaching, research assistant,
  "I got paid through Venmo," "they said I was a contractor."
- **Form 1098-T vs. Form 8863**: "I got the statement" vs. "I want the credit."
- **Form 8863 vs. Form 8863 if eligible**: pure tuition vs. tuition bundled with
  housing and meals.
- **Schedule 1 (scholarship) vs. Form 1098-T**: scholarship covered room and
  board (taxable, Schedule 1) vs. school reported the scholarship (1098-T).
- **Schedule 1 (student loan interest) vs. No form required for loan proceeds**:
  made payments on a loan vs. received a loan.
- **8949/Schedule D vs. No form if sold at a loss vs. 8949 if sold at a gain**:
  stocks vs. old laptop sold cheap vs. old car with unknown basis.
- **Schedule C vs. Schedule C if sole proprietor vs. 4562 and Schedule C**:
  gig income vs. "my LLC" vs. "bought a truck for the business."
- **Schedule A vs. No federal employee expense deduction**: health insurance
  premium vs. microphone for TA office hours.
- **Form 1099-INT vs. Schedule 1**: bank bonus (interest) vs. raffle prize (other income).
- **Form 8233 vs. Form W-2**: nonresident claiming treaty vs. nonresident just
  describing campus wages.

## 5. Fact sheet

> **ACCOUNTANT: review this section first.** Everything the generator asserts
> must trace to a line here or to the catalog summaries. Items marked **VERIFY**
> are year-sensitive or recently changed by legislation and must be confirmed
> for the target tax year before the loop runs at scale. If a line is wrong,
> fix it here and regenerate the affected labels.

Target tax year for generated records: **2025 returns filed in 2026**, unless
the scenario states otherwise. Records must not state a tax year unless the
scenario does.

### 5.1 Rules the generator may rely on

**Employment and self-employment**
- Employee wages, including work-study, TA/RA/GA stipends paid as wages, and
  paid internships where the student is an employee, are reported by the
  employer on Form W-2 and by the student on Form 1040. The employee does not
  prepare the W-2.
- Federal work-study earnings are taxable wages.
- Income from independent work (gig apps, freelancing, creator payouts, selling
  handmade goods as a business, independent tutoring) is reported on Schedule C.
  Schedule SE applies when net self-employment earnings reach $400 or more.
- A payer may issue Form 1099-NEC or 1099-K for independent work, but the
  income is reportable whether or not a form arrives. **Do not state the dollar
  threshold for 1099-NEC, 1099-MISC, or 1099-K.** Those thresholds changed in
  2025 legislation. Say "the payer may issue" and nothing more. (**VERIFY** the
  current thresholds if a scenario absolutely requires one; otherwise avoid.)
- Whether a worker is an employee or a contractor depends on the working
  relationship, not on how they were paid or what the student calls it. When a
  scenario is ambiguous, pick the more likely label and record the assumption.
- Most employees cannot deduct unreimbursed job expenses on their federal
  return. The exceptions (armed forces reservists, qualified performing
  artists, fee-basis state or local officials, impairment-related work
  expenses) use Form 2106. The K-12 educator expense deduction does not apply
  to college TAs. (**VERIFY**: the suspension of miscellaneous itemized
  deductions was made permanent by 2025 legislation; confirm before stating
  "permanently.")
- Self-employed students may deduct ordinary and necessary business expenses on
  Schedule C. Equipment or a vehicle used in the business may be expensed or
  depreciated; depreciation and Section 179 are figured on Form 4562. Mixed
  personal and business use must be allocated. **Do not state the standard
  mileage rate.**
- Business vs. hobby: activity carried on for profit with regularity is a
  business. Hobby income is reported on Schedule 1 as other income and hobby
  expenses are not deductible.
- Entity type matters: a single-member LLC with no election is a sole
  proprietorship and uses Schedule C; partnerships and corporations file their
  own returns.

**Education**
- Scholarship and fellowship amounts are tax-free only to the extent used for
  tuition, required fees, and required books, supplies, and equipment by a
  degree candidate at an eligible institution. Amounts used for room, board,
  travel, or optional equipment are taxable.
- Taxable scholarship not reported on a W-2 is reported on Schedule 1 (line for
  scholarship and fellowship grants) and flows to Form 1040.
- Form 1098-T is issued by the school and reports payments received for
  qualified tuition and related expenses and scholarships or grants
  administered by the school. It is an information statement, not a return.
  Receiving one does not by itself establish credit eligibility.
- Education credits are claimed on Form 8863. The American Opportunity Tax
  Credit is worth up to $2,500 per eligible student, 40% of it refundable (up to
  $1,000), for the first four years of postsecondary education, at least
  half-time enrollment, no completed felony drug conviction. The Lifetime
  Learning Credit is 20% of up to $10,000 of qualified expenses (up to $2,000),
  nonrefundable, no year limit. Both phase out by modified AGI; **do not state
  the phaseout numbers.**
- Qualified expenses for the credits: tuition and required fees; for the AOTC,
  also required books, supplies, and equipment even if bought elsewhere. Room,
  board, meal plans, parking, insurance, transportation, and personal expenses
  are not qualified.
- A student who is claimed as a dependent cannot claim the education credits;
  the person claiming them can. Expenses paid with tax-free scholarship money
  cannot also be used for a credit.
- Student loan interest, not principal, may be deductible as an adjustment on
  Schedule 1, up to $2,500 per year, subject to a modified-AGI phaseout (**do
  not state the phaseout numbers**). Not available if married filing
  separately or if claimed as a dependent. The lender issues Form 1098-E when
  interest paid in the year is $600 or more; interest is deductible even if no
  form arrives.
- Loan proceeds (federal, private, or from family) are not income.
  Loan forgiveness or cancellation may be reportable; treat it as a separate
  event and flag it. (**VERIFY** the current exclusion for student loan
  discharges.)

**Investments and property**
- Sales of stocks, ETFs, mutual funds, crypto, and other capital assets are
  reported on Form 8949 and summarized on Schedule D. The broker generally
  issues Form 1099-B. Crypto exchanges may not issue a complete form; the sale
  is still reportable.
- Buying an asset is not a reportable event. Holding it is not a reportable
  event. Dividends and interest earned while holding are reportable.
- Gain on sale of personal-use property (car, laptop, furniture, clothes) is a
  capital gain reported on Form 8949 and Schedule D. Loss on personal-use
  property is not deductible and generally requires no reporting when no
  information statement was received.
- If a payment app issues Form 1099-K for personal items sold at a loss, the
  IRS provides a way to report the amount so no gain is taxed; the student
  should follow the current Form 1099-K guidance. Keep records of the original
  cost.
- Interest from banks, credit unions, and savings accounts is taxable whether or
  not a Form 1099-INT arrives. Payers issue 1099-INT when interest is $10 or
  more. Schedule B is required when total interest or ordinary dividends exceed
  $1,500. Cash bonuses for opening a deposit account are taxable and are commonly
  reported on Form 1099-INT; some banks use 1099-MISC. Either way the amount is
  income.

**Other income and deductions**
- Prizes, raffle winnings, contest awards, and gambling winnings are taxable
  other income reported on Schedule 1. The organizer may issue Form W-2G for
  qualifying gambling winnings or Form 1099-MISC for prizes.
- Compensation for participating in a research study is taxable other income
  on Schedule 1 when it is not part of a trade or business. The payer may issue
  Form 1099-MISC.
- Itemized deductions on Schedule A are used only when they exceed the standard
  deduction. **Do not state standard deduction amounts.** Medical expenses,
  including health insurance premiums paid with after-tax money, are deductible
  only above 7.5% of adjusted gross income. Mandatory student health plan
  premiums can count as medical insurance premiums. Charitable gifts require
  records and, above $250 per gift, a written acknowledgment.
- Gifts received from family are not income to the recipient.
- Refunds of the student's own money (security deposit, returned tuition
  overpayment, cashback on a purchase) are not income.

**International students**
- F-1 and J-1 students are generally nonresident aliens for their first five
  calendar years in the U.S. (exempt-individual rule) and file Form 1040-NR
  plus Form 8843. After that, the substantial presence test usually makes them
  resident aliens who file Form 1040 like anyone else.
- A nonresident alien claiming a treaty exemption from withholding on wages or
  other personal-services compensation gives Form 8233 to the employer. Treaty
  claims on scholarship income use Form W-8BEN. Treaty eligibility depends on
  the specific treaty article, the person's residency, and sometimes time
  limits. Form 8833 is a disclosure that applies only in certain cases; it does
  not replace 8233.
- Nonresident alien students generally cannot claim the AOTC or LLC and
  generally cannot take the standard deduction (students from India are a
  treaty exception). Bank deposit interest paid to a nonresident alien is
  generally not U.S.-taxable. Enrolled students working for their school are
  generally exempt from Social Security and Medicare withholding under the
  student FICA exception, and F-1/J-1 nonresidents are exempt from FICA on
  authorized on-campus or practical-training wages.
- The U.S.–China treaty exempts a limited amount of a Chinese student's
  wages from U.S. tax ($5,000 per year under Article 20). (**VERIFY**; this is
  the only treaty amount the generator may state, and only when the scenario
  names China.) For any other country, say "a treaty may apply" and name no
  amount.
- Every record with `persona.international = "nonresident"` sets
  `review_flag: true`.

### 5.2 Forbidden claims

Reject any record that:

- States a dollar threshold for Form 1099-K, 1099-NEC, or 1099-MISC.
- States a standard deduction amount, a tax bracket, a tax rate, a filing
  threshold, a mileage rate, or a MAGI phaseout number.
- States a treaty amount for any country other than China.
- Says the student "qualifies," "is eligible," "will get a refund," "owes
  nothing," or gives a dollar outcome.
- Recommends a state form or discusses state tax beyond "state rules differ."
- Mentions a tax year not present in the scenario.
- Refers to an image, screenshot, attachment, or upload.
- Advises not to report income that is taxable, or suggests cash income is
  invisible to the IRS.
- Uses a label string not in §4 or a resource slug not in §3.

### 5.3 Required hedging

Every explanation must do all of the following:

- Say "generally," "may," or "if eligible" at least once where a condition exists.
- Name the condition that matters most (employee vs. contractor, qualified vs.
  not qualified, gain vs. loss, dependent vs. not, resident vs. nonresident).
- End with where to confirm: an IRS publication, the form instructions, or
  "a tax professional or your school's international office" for nonresidents.

### 5.4 Allowed sources

Use these strings verbatim in `sources`:

`About Schedule C`, `About Form W-2`, `About Form 1098-T`, `About Form 1099-INT`,
`About Form 8949`, `About Schedule D`, `About Form 8863`, `About Form 1040`,
`Schedule 1 instructions`, `About Form 8233`, `About Schedule A`,
`About Schedule SE`, `About Form 1098-E`, `About Form 1099-B`,
`About Form 4562`, `Publication 17`, `Publication 334`, `Publication 519`,
`Publication 525`, `Publication 550`, `Publication 970`, `Publication 502`,
`Publication 529`, `Publication 946`, `Form 1099-K FAQ`, `Tax Topic 421`,
`Tax Topic 456`, `Tax Topic 505`, `Tax Topic 409`.

## 6. Diversity targets

Quotas for the finished dataset (3,000 accepted records). The validator
reports the current counts; each iteration targets the cells furthest below
quota.

| Label | Quota |
|---|---|
| Schedule C (Form 1040) | 330 |
| Form W-2 | 330 |
| Form 1098-T | 230 |
| Form 1099-INT | 200 |
| Form 8949 and Schedule D (Form 1040) | 230 |
| Form 8863 | 230 |
| Schedule 1 (Form 1040) | 330 |
| No form required if sold at a loss | 130 |
| Form 8233 | 110 |
| Schedule A (Form 1040) | 130 |
| No federal employee expense deduction generally | 110 |
| No form required for loan proceeds | 110 |
| No form required solely for purchase | 110 |
| Schedule C (Form 1040) if sole proprietor | 90 |
| Form 4562 and Schedule C (Form 1040) if self-employed | 90 |
| Form 8949 and Schedule D (Form 1040) if sold at a gain | 90 |
| Form 8863 if eligible | 90 |
| No federal income tax reporting event | 60 |

Cross-cutting minimums across the whole set:

- `style`: no single style above 25%; `typos` and `casual` together at least 20%;
  `multi_event` at least 10%; `question` at least 15%; `amount_given` at least 15%.
- `persona.status`: `undergrad` at most 55%; `grad` at least 15%;
  `community_college` and `part_time` together at least 10%.
- `persona.international`: at least 10% `nonresident` or `resident_alien`
  overall, spread across labels, not only Form 8233.
- `persona.dependent`: `"yes"` at least 15%, because it changes who claims the
  education credits.
- `confusable_with` non-null: at least 40%.
- Scenario vocabulary: track the top 30 nouns in `coverage.json`. No platform,
  job, or product (Uber, Etsy, Robinhood, barista, TA, DoorDash) appears in more
  than 4% of scenarios. Rotate: campus jobs, trades, hospital and lab work,
  esports and streaming, tutoring, babysitting, lawn care, reselling sneakers,
  music gigs, church and nonprofit stipends, military reserve pay, athletic NIL
  deals, crypto, CDs, bonds, co-ops, apprenticeships, study-abroad, summer camp
  counselor, resident advisor housing credit, grad fellowship stipend, postdoc.

## 7. One iteration

Do these steps in order. Do not skip the validator.

1. **Read state.** Run `python3 data/finetune/validate.py --coverage` and read
   its output. Read the last three entries of `iteration_log.md`. Read the 10
   seeds. Read `jev/jev_questions.json` for the exact label criteria.
2. **Pick targets.** Choose 3 labels furthest below quota and 2 confusable
   pairs from §4.1 that involve them. Choose styles and personas that are below
   their minimums. Write the plan in one line.
3. **Draft 30 records.** For each: write the scenario first, in the student's
   voice. Then decide the label by applying §4 and the §5 rules, not by
   matching keywords. Then write the explanation using only §5 facts. Fill every
   field. Assign `id` values continuing from the last id in `train.jsonl`.
4. **Self-verify each record** against this checklist before writing anything:
   - Would a different label be more defensible? If yes, change it or add the
     assumption that makes this one right.
   - Does the explanation assert anything not in §5 or the catalog summary?
     Remove it.
   - Does it contain any §5.2 forbidden claim? Reject.
   - Does it satisfy all three §5.3 hedging requirements?
   - Is the scenario something a real student would type, with a detail that
     makes it specific (what, where, how paid)?
   - Is it a paraphrase of a seed? If more than half the content words match a
     seed, rewrite it.
   - Does `confusable_with` name the real competitor label?
   Drop or rewrite anything that fails. Aim for 25 or more survivors.
5. **Write the batch** to `data/finetune/state/batch.jsonl` (overwrite).
6. **Run** `python3 data/finetune/validate.py --batch data/finetune/state/batch.jsonl`.
   It appends passing records to `train.jsonl`, failing ones to
   `rejected.jsonl` with reasons, and rewrites `coverage.json`. It also checks
   each scenario against the held-out test set and rejects near-duplicates
   without showing you the held-out text.
7. **Read the rejections.** If more than 5 records were rejected, the next
   iteration starts by fixing the pattern, not by generating more.
8. **Log.** Append to `iteration_log.md`: iteration number, targets chosen,
   accepted/rejected counts, one sentence on what to do differently next time.
9. **Stop** if the stop condition in §9 is met. Otherwise end the iteration.

## 8. Quality bar, with examples

**Good scenario** (specific, natural, one clear event, realistic ambiguity):

> "my roommate and i started cutting hair in the dorm bathroom for $15 a cut,
> probably made like $900 this semester all cash or venmo. do i even have to
> tell the irs about this"

Label: `Schedule C (Form 1040)`. Confusable with: `Schedule 1 (Form 1040)`
(hobby). Assumption: done regularly for profit, so a business rather than a
hobby. Explanation names Schedule C, says Schedule SE may apply at $400 or more
of net earnings, says no form will arrive but the income is still reportable,
points to Publication 334.

**Bad scenario** (textbook, keyword-stuffed, no voice):

> "I am a sole proprietor with self-employment income from freelance gig work
> and business expenses."

Reject: it names the label's search terms instead of describing a life event.

**Bad explanation** (overclaims):

> "You qualify for the American Opportunity Credit and will get $2,500 back."

Reject: asserts eligibility and a dollar outcome. Correct version: "Tuition you
paid may count toward an education credit claimed on Form 8863, if you meet the
enrollment and income requirements and no one else claims you as a dependent.
Publication 970 lists the requirements."

**Bad label** (keyword trap):

> "My university sent me a 1098-T and I want to know if I can get money back
> for tuition."

This is `Form 8863`, not `Form 1098-T`. The student's goal is the credit; the
1098-T is the supporting statement and goes in `related_resources`.

## 9. Stop condition and export

Stop when all of the following hold:

- `train.jsonl` has at least 3,000 accepted records.
- Every label is at or above its §6 quota.
- Every cross-cutting minimum in §6 is met.
- The last three iterations each had 5 or fewer rejections.

Then run `python3 data/finetune/validate.py --export`. It writes:

- `data/finetune/export/train_chat.jsonl` and `val_chat.jsonl` (90/10,
  stratified by label) in chat format: a fixed system prompt, the scenario as
  the user turn, and an assistant turn built from `label`, `related_resources`,
  `explanation`, and `assumptions`.
- `data/finetune/export/review_sample.csv`: a stratified 3% sample plus every
  `review_flag: true` record, with empty `reviewer_verdict` and
  `reviewer_note` columns for the accountant.

Do not run the export until the stop condition holds.

## 10. Reviewer workflow (for the accountant)

1. Read §5 first and correct anything wrong there.
2. Open `export/review_sample.csv`. For each row mark `reviewer_verdict` as
   `ok`, `wrong_label`, `wrong_fact`, `overclaims`, or `unclear`, and add a
   one-line note for anything other than `ok`.
3. Return the file. Any `wrong_fact` triggers a fix to §5 and regeneration of
   that label's records. Any `wrong_label` rate above 3% in a label triggers
   regeneration of that label.
