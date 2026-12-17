# Curious CartPole: team code + Stage 5 experiments
- team_parts/: the files submitted by Persons 1-7, unchanged.
- experiments/runner.py: all Stage 5 runs (seeds 42-44). Imports Person 5's and 6's code and loads Person 7's notebook cells.
- experiments/analyze.py: builds the figures, GIF and summary tables from experiments/res/.
- experiments/res/: one JSON per run plus trained weights (*_best.pth, *_last.pth).

## Run
    pip install torch "gymnasium[classic-control]" numpy matplotlib pillow
    cd experiments
    python analyze.py          # rebuild figures from saved results
    python runner.py           # train missing runs; repeat until it prints 54 / 54
To retrain from scratch, delete res/*.json and create an empty state/ folder.
Exact numbers can differ slightly across machines and library versions (used: torch 2.5.1, CPU).
