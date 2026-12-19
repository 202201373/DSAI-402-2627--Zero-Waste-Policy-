# DSAI 402 Final Project Submission: FreshPrice

**Track: Innovator / Entrepreneur** · Team *freshprice*

| Member | ID |
|---|---|
| Reem Ehab | 202201373 |
| Tasneem Ashraf | 202201573 |
| Abdalrahman Khaled | 202201655 |

**Mentor:** Omar Khaled Rady, Faculty of Commerce and Business Administration, Helwan University

## Docker Hub repository

https://hub.docker.com/r/reem21/dsai402-2627-freshprice (private; instructors added as collaborators with read access)

## Commands

```
docker pull reem21/dsai402-2627-freshprice:final
docker run --rm reem21/dsai402-2627-freshprice:final
```

The default command loads the trained PPO and DQN agents and evaluates them against 4 non-RL baselines on 600 fixed held-out test batches. It also runs the reward ablation, PPO vs. DQN comparison, stress tests, failure analysis, and an example batch, and prints all numbers. CPU only, no training, about 1–2 minutes (68–82 seconds measured locally on Windows CPU).

Optional:

```
docker run --rm -p 8501:8501 reem21/dsai402-2627-freshprice:final demo    # dashboard on http://localhost:8501
docker run --rm reem21/dsai402-2627-freshprice:final test                  # 13 unit tests
```

## Contents of this PDF

1. Final report
2. Slides
3. Mentor checkpoints and comments (verification note)
4. Feasibility memo (Innovator track)
