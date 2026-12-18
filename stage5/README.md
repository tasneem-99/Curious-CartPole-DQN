# Stage 5, Section 4.6: 500-episode architecture and buffer comparison

    pip install torch "gymnasium[classic-control]" numpy matplotlib pillow
    cd stage5
    python stage5.py            # trains the 15 runs (5 configurations x seeds 0, 1, 2), about 25 minutes on one CPU core
    python stage5.py --report   # rebuilds summary.csv, new_arch.png, policy_map.png and cartpole_agent.gif from results/

- `team_dqn.py`: the team's buffer, network, epsilon-greedy, epsilon decay and Bellman update (Persons 2-5), plus Person 6's greedy validation. Only change: gradient clipping at norm 1.0.
- `results/`: one JSON per run and the saved best and last weights (`*_best.pth`, `*_last.pth`).
- Every saved checkpoint is reloaded and re-tested; the JSON field `reload_ok` is true when the scores are identical.
