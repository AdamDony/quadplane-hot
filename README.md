# Safe longitudinal hand-off control of a quadplane VTOL with a history-conditioned transformer (HOT)

Author: Md Nur-A-Adam Dony ([AdamDony](https://github.com/AdamDony)).

Controller, lift-safety module, physics-informed training, baselines, evaluation campaigns with every result, PX4
software-in-the-loop set-up with its logs, figure sources and article sources of

> M. N.-A.-A. Dony and M. A. Islam, "Safe longitudinal hand-off control of a quadplane VTOL across an uncertain plant family
> with a history-conditioned transformer," *Neurocomputing*, vol. 714, 135783, 2027.
> [doi:10.1016/j.neucom.2026.135783](https://doi.org/10.1016/j.neucom.2026.135783). Version of the article: tag `v1.1`.

Every number, table and figure of the article is produced by the scripts in this repository from the files in `results/`,
`figdata/` and `code/runs/`; the commands below regenerate them. The telemetry of the identification flight and the CFD data
of the aircraft are in the dataset repository [quadplane-px4-flight-data](https://github.com/AdamDony/quadplane-px4-flight-data);
the identified plant parameters derived from them are in `code/ident.json`. The signals of the 15 flights used to
re-identify and cross-validate the plant family (Section 7.2 of the article) are in `data/flights/ident/`, with the scripts
that produced them in `data/flights/tools/`. The solver of the nominal-model MPC baseline and the trim
routine, the nominal parameters and the thrust-state propagation of the software-in-the-loop node come from the sibling repository
[quadplane-mpc-handoff](https://github.com/AdamDony/quadplane-mpc-handoff): clone it next to this one or point
`QUADPLANE_MPC` at its `code/` folder.

## Layout

| path | content |
|---|---|
| `code/hot/plant.py`, `plant_torch.py` | five-state longitudinal model (NumPy evaluation plant with post-stall fold; differentiable PyTorch model), parameter box, trims |
| `code/hot/net.py` | HOT (window encoder SWE, plant-inference attention PIA, bounded head BPH), MLP and LSTM policies, Lipschitz bound |
| `code/hot/bsf.py` | lift-safety module LSM: backup law, settled neighbourhood, constraints, set-membership contraction, certification and filter |
| `code/hot/train.py` | physics-informed training by truncated backpropagation through the model (domain randomisation, gusts, noise, curriculum, validation-based checkpoint) |
| `code/hot/controllers.py`, `mpc_baseline.py`, `rl_env.py`, `rl_train.py` | threshold rule, lift-sharing schedule, gain-scheduled PID, nominal-model MPC, PPO/SAC agents |
| `code/hot/evaluate.py`, `campaign.py`, `campaign_variant.py` | closed-loop episodes and the evaluation cells (nominal, 100 unseen plants, out-of-box, gusts, noise, recorded flight states, ablation variants) |
| `code/hot/stats.py`, `gen_tables.py`, `gen_numbers.py`, `export_figdata.py`, `make_boxfig.py`, `make_ablfig.py`, `interp.py`, `timing.py` | statistics (Wilcoxon, Friedman), tables, number macros, figure data, interpretability and timing |
| `code/hot/sil_node_hot.py`, `sil_analyze_hot.py`, `code/sil/` | PX4 firmware-in-the-loop node, its logs and the SIH airframe patch |
| `code/run_*.sh` | the pipelines that produced the article: training, campaigns, ablation, SIL, final assembly |
| `code/runs/` | trained weights, configurations and training histories (`hot_v4` is the article's HOT; `mlp_v2`, `lstm_v2` and the `hot_*` variants are the baselines and ablations; `hot_v3` is HOT trained with the 15 s horizon of the MLP and LSTM; `ppo_tuned`, `sac_tuned` are the tuned PPO/SAC agents) |
| `data/flights/` | signals of the 15 flights of the plant family (`sess*_sig.npz`), per-flight identification (`flights.json`) and cross-validation (`xval.json`) |
| `results/` | every campaign result (JSON rows per episode), trajectories (`traj_*.npz`), statistics, timing, interpretability, SIL summary, logs |
| `figdata/`, `figsrc/` | pgfplots data and TikZ sources of every figure |
| `paper/`, `submission/` | article sources with the generated `numbers.tex` and `tables/`, the flat submission files and the compiled PDF |
| `design/` | design dossier of the architecture and the module, numerical verification of the settled neighbourhood |

## Reproducing the article

Python 3.10 with `numpy`, `scipy`, `torch`; `stable-baselines3` and `gymnasium` for the PPO/SAC baselines; `pymavlink`
for the software-in-the-loop node; `pdflatex` with `pgfplots` for the figures.

```bash
cd code
python hot/train.py --tag hot_v4 --iters 800 --batch 32 --nmin 60 --nmax 400 --L 32 --d 48 --lr 2e-4   # HOT (horizon to 20 s)
python hot/train.py --tag hot_v3 --iters 800 --batch 32 --nmin 60 --nmax 300 --L 32 --d 48 --lr 2e-4   # HOT with the 15 s horizon of the MLP and LSTM
python hot/train.py --tag mlp_v2 --arch mlp --iters 800 --batch 32 --nmin 60 --nmax 300 --L 32 --lr 2e-4 # MLP baseline (likewise --tag lstm_v2 --arch lstm)
python hot/train.py --tag hot_nophys --no_phys --iters 500 --batch 32 --nmin 60 --nmax 300 --lr 2e-4   # ablation variants (likewise --no_aux, --L 8, --d 32, --blocks 1)
python hot/rl_study.py --algo ppo --lr 0.0003 --seed 0 --steps 1000000                                # PPO and SAC tuning study (run_revision2.sh); best checkpoints: code/runs/ppo_tuned.zip, sac_tuned.zip
bash run_hot_campaign.sh hot; python hot/campaign.py hot_nofilter nominal cross --save_traj             # Tables 5-7, Figs. 6-9
python hot/campaign.py threshold nominal cross outbox gust noise replay --save_traj                       # baselines (likewise schedule, gspid, mpc, ppo, sac)
python hot/interp.py hot_v4; python hot/timing.py hot_v4                                                # Fig. 12, Table 8
python hot/stats.py; python hot/export_figdata.py; python hot/gen_tables.py; python hot/make_boxfig.py; python hot/gen_numbers.py
bash run_ablation_parallel.sh                                                                           # Fig. 11 (variants)
SPEED=0.25 bash run_sil_hot.sh                                                                          # Fig. 10 (needs PX4 v1.17 built with code/sil/px4_sih_quadplane.patch)
# revision 1: campaigns, analysis checks and the numbers of the revised article
bash run_final.sh; bash run_revision.sh; bash run_revision2.sh; bash run_revision3.sh                      # campaigns of the revision (campaign_rev.py), end pairs, ablations
python hot/loop_lmi.py; python hot/timing.py; python hot/timing_dl.py                                     # Lemma 1, update times, deadline
python hot/stats_rev.py; python hot/gen_numbers_rev.py                                                    # statistics, tables and macros (paper/numbers_rev.tex)
```

The numerical test of Assumption 1 on the end pairs of the module (Proposition 1) is `code/hot/verify_endpairs.py`; its
results are in `design/endpairs_*.json`.
Figures: `cd figsrc && pdflatex figNN_*.tex`. Article: `cd paper && pdflatex main.tex` (three passes).
