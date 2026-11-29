# Political Fact or Fiction

Politicians use numbers all the time: "we created 76,800 jobs", "unemployment is the lowest in 50 years". This is an AI agent that checks those numbers against official government data and shows exactly where each number comes from.

## Why I built this

I grew up at a time when "fake news" was being thrown around and egregious claims were being made in political speeches. It made me and my peers skeptical of everything and unsure what to believe. I built this checker to help with that problem: a way to check a number against the official source, no matter who said it.

## The results

I tested it on 507 real claims that PolitiFact had already rated. None of them were used to write the prompts, so the test would be a fair one.

![Opus 5.5 answered 84% of checkable claims, matched PolitiFact on 84% of clear true/false claims, wrongly said "Accurate" on 3% of false claims, and cost $2.25. Haiku 5.5 scored 67%, 74%, 11% and $0.11.](docs/results.png)

The number I care about most is the third one. The agent said "Accurate" 34 times, and PolitiFact had rated only one of those claims False. Calling a false claim accurate is the mistake that would hurt people's trust the most, so it's the one I worked hardest to prevent.

It also knows what it can't check. I hand-tagged 104 of the 507 claims as answerable with this data. It answered 87 of those (84%) and only 18 of the other 403 (4%). For everything else it said "can't verify" instead of guessing. On clear-cut claims, rated True or False by PolitiFact, it agreed 31 times out of 37.

There's also one lower score, and I want to be open about it. On PolitiFact's full three-way scale (true, mixed, false), it matched 41 of 105 answers (39%). Always guessing the most common rating would get 41%. I went through those cases one by one, and they turned into my favorite finding of the project.

**PolitiFact isn't only grading the number.** Of the 34 claims my tool called Accurate, PolitiFact rated 16 as Half True or Mostly True. Take "Under Lee Fisher, Ohio lost nearly 400,000 jobs." The data says Ohio lost 405,100. PolitiFact rated it Half True because it questioned how much one state official could be responsible for a national recession. Software can tell you whether a number is right. Weighing context and responsibility is something people do really well. I see it as a nice split: the tool checks the numbers, and people weigh the context.

## How it works

The core rule: **the AI decides what to look up, and plain code does all the math.**

Picture a research assistant with an almanac and a calculator. The assistant reads the claim and finds the right table. The calculator does the arithmetic, and it can't invent a number. Here, Claude plays the assistant and Python plays the calculator. Claude has to fill in a strict form (*structured output*: the model must answer in an exact format that code can validate). That's why every number in a verdict traces back to a real data point.

1. **Plan.** Claude reads the claim and its date. It picks one data series from an approved list of 289, the time period, the number the speaker used, and how they hedged it ("more than", "nearly", "about"). If nothing fits, it says "can't verify" and stops there.
2. **Fetch.** Python pulls the series from [FRED](https://fred.stlouisfed.org/), the Federal Reserve's free database of statistics from the Bureau of Labor Statistics, Census and others. It only uses data that was published by the date of the claim. Judging a 2011 speech with numbers released in 2012 wouldn't be fair.
3. **Check.** Python runs one of 8 checks: level, change, percent change, "lowest/highest since", streak, state ranking, ratio, or gap.
4. **Verdict.** Accurate, Close, Inaccurate, or Can't verify, with the data points and source links attached.

I could have let the model search the web and write its own verdict. That would have been faster to build, but it leaves room for the model to quote a statistic that doesn't exist. For a fact-checker, accuracy comes first, so I kept all the math in code.

## Picking a model (and what it cost)

I ran the full test on a big model, Claude Opus 5.5, and a small one, Claude Haiku 5.5. Haiku did all 507 claims for $0.11, which is 20 times cheaper. It also answered fewer claims (67%) and called 3 false claims "Accurate" instead of 1. For a tool people rely on, I think the extra $2 is well worth it.

Opus cost $2.25 for all 507 claims, under half a cent each, at about 2 seconds per claim. I'd budgeted about 3 cents a claim, so it came in roughly 7 times cheaper. Two reasons. Most claims end in a quick "can't verify". And the long instruction sheet, including the list of 289 series, is cached (*prompt caching*: the API stores it once and charges a fraction to reuse it). The whole evaluation, practice runs included, cost $2.59, and every run had a hard spending cap. The agent experiments below brought the total to $4.19.

## Version 2: letting it work like an agent

The first version runs in a straight line: one plan, then the math. Real fact-checkers don't work that way. They look something up, notice it doesn't quite match, try another angle, and ask a colleague to double-check. So I rebuilt the planning step as an agent with [LangGraph](https://langchain-ai.github.io/langgraph/), LangChain's library for building agents as graphs (*a graph*: a flowchart of steps, where the model's choices decide which arrow to follow next).

```
claim -> planner (Claude) --tool calls--> tools (Python) --results--> back to the planner
              |
              | submit_verdict
              v
          reviewer (Claude) --problem found--> back to the planner (once)
              |
              | approved
              v
           verdict
```

The planner now has four tools and picks its own path: `search_series` to find the right data, `get_data` to look at the numbers before choosing a check, `run_check` to run one of the 8 checks, and `submit_verdict` to finish. If a lookup fails, the error goes back to the planner so it can try again. A separate reviewer reads the claim and the evidence and can send the work back once with a note on what to fix. The same safety rule still holds: the final rating comes from the checks, never from the model. Each claim is capped at 8 planner steps, every run has a spending cap, and every step is saved in a readable log, like this one:

```
planner -> run_check
  run_check({"operation": "streak", "series_id": "UNRATE", "claimed_value": 36, ...}) -> check #1: Unemployment rate was above 8.0 for 36 straight periods up to Jan 2012 → accurate
planner -> submit_verdict
reviewer: approved
```

**Did it help?** I compared it with version 1 on the same claims. Haiku ran all 507. For Opus I could afford a balanced sample of 49 claims (I set out to run 60, and the spending cap stopped it at 49).

| | Haiku v1 | Haiku agent | Opus v1 (same 49) | Opus agent (49) |
|---|---|---|---|---|
| Checkable claims answered | 70 of 104 | **97 of 104** | 22 of 24 | 23 of 24 |
| Uncheckable claims it tried anyway | 13 of 403 | 41 of 403 | 2 of 25 | 3 of 25 |
| Clear-cut claims matched | 23 of 31 | 38 of 53 | 6 of 8 | 8 of 9 |
| Serious errors | 8 | 15 | 2 | 1 |
| Cost per claim | $0.0002 | $0.0009 | $0.006 | $0.023 |
| Seconds per claim | 2.6 | 6.6 | 2.8 | 7.8 |

The agent made Haiku much more thorough. It answered 93% of the checkable claims instead of 67%, and that's the biggest change in the whole project. It also got bolder: it tried more claims it shouldn't have, and it made more serious mistakes, mostly units (the data counts jobs in thousands, so it sometimes typed 36,000 jobs as 36,000 thousand, which is 36 million) and picking the wrong end date. The reviewer sent work back 68 times, but because it's the same small model, it missed some of these.

With Opus, the agent made one serious error instead of two and never called a false claim "Accurate". That's encouraging, but 49 claims is too few to call it a real difference, and it costs about 4 times as much per claim. So my honest takeaway: the agent loop is a great way to get more out of a small model, as long as something stronger is checking its work. Next I'd love to try Haiku as the planner with Opus as the reviewer, and a simple code check that flags a claimed number 1,000 times bigger than the data.

## Testing it (and the bugs that were mine)

The claims come from [LIAR2](https://github.com/chengxuphd/liar2), a public set of 22,962 PolitiFact fact-checks with dates and ratings. I filtered it to 507 claims that contain a number, then tagged by hand which ones FRED can actually answer. A separate practice set of 40 claims was for trying prompts and hunting bugs. 17 unit tests check the math against facts that were widely reported at the time, like unemployment staying above 8% for 36 straight months up to January 2012.

I read every serious error by hand. Interestingly, the three biggest issues turned out to be bugs in my own math code, not the AI.

1. A tiny month-to-month wobble turned "women's unemployment is the lowest in nearly 70 years" into "lowest since 2019". The check now uses the recent low.
2. "Iowa had one of the 10 lowest unemployment rates" was graded as "exactly 10th", and tied states didn't share a rank.
3. A state-vs-nation comparison used August numbers for the state and September for the US, because national data comes out first.

I found the first bug on the practice set. The other two showed up while I was reading test results, so I want to be clear about what I changed: I fixed only the math, never the prompts. Then I re-scored the saved answers without calling the model again. On clear-cut claims, Opus went from 30 of 38 to 31 of 37.

## Limitations

- **Revised data.** FRED serves today's revised numbers, not what was published at the time. Wisconsin's 2011 job losses were later revised into gains, so a claim that was true then can look false now. [ALFRED](https://alfred.stlouisfed.org/) keeps the old versions, and if I did this again I'd use it from day one.
- **Context and blame** are out of scope, by design (see the Lee Fisher example).
- **"Since I took office"** should count from the month *before* someone took office. For one Florida claim the tool started a month late, which made a gain of 54,600 jobs look like 35,600.
- **Ambiguous wording.** "5% higher" can mean 5 percentage points or 5% more, and the model doesn't always pick the speaker's meaning.
- **Dates.** LIAR2 dates are article dates, usually a few days after the claim.
- **Small sample.** Only 104 claims are checkable, so treat the percentages as ballpark.

## Run it

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...

python -m factcheck claim "Since I took office, we've created 76,800 jobs." --date 2011-06-17 --speaker "rick scott"
python -m pytest -q tests                              # math tests, no API key needed
python scripts/run_eval.py --set test --max-cost 3     # full evaluation with a spending cap
python scripts/rescore.py eval/results/<file>.jsonl    # re-score saved answers for free

# version 2, the LangGraph agent (prints every step)
python -m factcheck claim "Unemployment has been above 8 percent for 36 straight months." --date 2012-02-14 --agent
python scripts/run_agent_eval.py --model claude-haiku-5-5 --set test --max-cost 0.50
```

## What's in here

- `factcheck/agent.py`: the planning step and the prompts
- `factcheck/graph_agent.py`: version 2, the LangGraph agent with tools, the reviewer and the step log
- `factcheck/checks.py`: the 8 checks and the scoring rules
- `factcheck/fred.py`, `factcheck/catalog.py`: data fetching, publication dates, the 289 approved series
- `factcheck/llm.py`: one interface for Claude or a free local model through Ollama
- `scripts/`: evaluation, free re-scoring, and the chart
- `eval/`: the practice and test sets, plus every model answer in `eval/results/`
- `tests/`: the math tests, plus agent tests that use a scripted stand-in for the model (no API calls)

**Built with** Python, LangGraph and LangChain, the Claude API, pandas, Pydantic, pytest and FRED data.

---

Built by Mihika Yadav · [LinkedIn](https://www.linkedin.com/in/mihikayadav/) · [GitHub](https://github.com/mihikay)
