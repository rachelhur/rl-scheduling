"""Train a Q-learning policy from scratch on `SimBlancoEnv` with online reinforcement learning (RL).

Builds the env from the config's online program section, on DES's expert schedule (from the field feature cache)
and the site-conditions timeline, collects epsilon-greedy policy steps from `online.train.num_workers` parallel
envs into a replay buffer, and trains on it. Writes the standard run layout: the resolved config, the NormStats
(fitted on the field feature cache's training nights, constant ranges for the features the cache does not hold),
checkpoints with `model.pt`, metrics, and logs.

Usage::

    run-train-online -c <online experiment yaml>
"""
import argparse
import json
import logging
import time
from functools import partial

from skyway.configs.enums import is_field_level
from skyway.configs.paths import field_feature_cache_dir, lookups_dir, resolve_data_dir, workspace
from skyway.data.dataset import fit_training_night_norm_stats
from skyway.data.feature_cache import FieldFeatureCache
from skyway.data.features.field_features import expand_field_feature_names
from skyway.data.features.glob_features import GLOBAL_FEATURE_RANGES, global_norm_stats
from skyway.data.features.normalizations import build_normalizer_kwargs, setup_feature_names
from skyway.data.lookup_tables import TrainLookupTables
from skyway.data.norm_stats import NormStats
from skyway.data.site_conditions import SiteConditionsTimeline
from skyway.environment.sim_env import SimBlancoEnv
from skyway.experiment.held_out_blocks import is_held_out, training_nights
from skyway.experiment.schema import ActionConstraints, ExperimentConfig, load_and_validate, resolve_and_save
from skyway.experiment.splits import NightSplit
from skyway.io.logger_utils import configure_logger
from skyway.rl.online_trainer import OnlineTrainer
from skyway.rl.registry import build_algorithm
from skyway.rl.rollouts import ReplayBuffer, RolloutCollector
from skyway.scripts.calibrate_online_reward import load_expert_schedule
from skyway.scripts.train import setup_result_outdirs
from skyway.survey.profiles import DES
from skyway.utils.sys_utils import get_system_device, seed_everything

logger = logging.getLogger(__name__)


def get_args() -> argparse.Namespace:
    """Command-line arguments."""
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     description="Train a policy from scratch with online RL on SimBlancoEnv.")
    parser.add_argument("-c", "--cfg", type=str, required=True,
                        help="Experiment config with an online program section.")
    parser.add_argument("-l", "--logging_level", type=str, default="info", help="Logging level.")
    return parser.parse_args()


def global_feature_names(cfg: ExperimentConfig) -> list[str]:
    """Expanded global feature names of the env's observation, in order."""
    norm_kwargs = build_normalizer_kwargs(cfg.data.norm, survey=DES)
    names, _ = setup_feature_names(cfg.data.global_features, [], norm_kwargs["cyclical_feature_names"],
                                   norm_kwargs["do_cyclical_norm"], do_filt=True, survey=DES)
    return names


def _has_constant_range(name: str) -> bool:
    """Whether an expanded or base global feature name has its base in GLOBAL_FEATURE_RANGES."""
    return any(name == b or name.startswith(f"{b}_") for b in GLOBAL_FEATURE_RANGES)


def with_observation_dims(cfg: ExperimentConfig) -> ExperimentConfig:
    """
    Config with the observation's dimensions filled in from its feature names.

    Parameters
    ----------
    cfg : ExperimentConfig
        Field-level experiment config.

    Returns
    -------
    ExperimentConfig
        Copy with `data.state_dim` and `data.candidate_state_dim`.
    """
    data = cfg.data.model_copy(update=dict(
        state_dim=len(global_feature_names(cfg)),
        candidate_state_dim=len(expand_field_feature_names(list(cfg.data.field_features), survey=DES))))
    return cfg.model_copy(update={"data": data})


def fit_norm_stats(cfg: ExperimentConfig, lookups: TrainLookupTables) -> NormStats:
    """
    NormStats of the env's observation: fitted on the field feature cache's training nights for the global features
    the cache holds, constant ranges (`global_norm_stats`) for the rest, and constant field-feature ranges.

    Parameters
    ----------
    cfg : ExperimentConfig
        Field-level experiment config.
    lookups : TrainLookupTables
        Lookup tables of the cache's survey.

    Returns
    -------
    NormStats
        Normalization parameters of every observed feature.
    """
    data_dir = resolve_data_dir(cfg.data.data_dir)
    cache = FieldFeatureCache.load(field_feature_cache_dir(data_dir), mmap=True, start_date=cfg.data.start_date,
                                   end_date=cfg.data.end_date, acceptance=cfg.data.acceptance)
    fit_data = cfg.data.model_copy(update=dict(
        global_features=[f for f in cfg.data.global_features if not _has_constant_range(f)],
        condition_forecasters=None))
    fitted = fit_training_night_norm_stats(cache, cfg.model_copy(update={"data": fit_data}), lookups)
    return fitted.with_global_stats(global_norm_stats([n for n in global_feature_names(cfg) if _has_constant_range(n)]))


def night_split(nights: list[str], cfg: ExperimentConfig) -> NightSplit:
    """Training nights, and the DES nights of the validation and test held-out blocks."""
    blocks = cfg.online.held_out_blocks
    split_nights = {split: [n for n in nights if is_held_out(n, [b for b in blocks if b.split == split])]
                    for split in ("validation", "test")}
    return NightSplit(train=training_nights(nights, blocks), val=split_nights["validation"],
                      test=split_nights["test"], seed=cfg.train.seed)


def main() -> None:
    """Build the env, train online, and write the run layout."""
    args = get_args()
    cfg = load_and_validate(args.cfg)
    if cfg.online is None or not is_field_level(cfg.data.action_space):
        raise ValueError(f"{args.cfg} needs a field-level action space and an online program section.")
    if cfg.train.lr_scheduler is not None:
        raise ValueError("Online training uses a constant learning rate (train.lr_scheduler: null).")
    run_paths = setup_result_outdirs(cfg)
    configure_logger(level=args.logging_level, log_to_stdout=True, log_to_file=True, outdir=run_paths.logs,
                     filename="train.log")
    seed_everything(cfg.train.seed)
    device = get_system_device()
    logger.info(f"Training {args.cfg} online into {run_paths.root} on {device}")

    lookups = TrainLookupTables.load_from_dir(lookups_dir(resolve_data_dir(cfg.data.data_dir)),
                                              acceptance=cfg.data.acceptance)
    timeline = SiteConditionsTimeline.load(workspace().site_conditions, config=cfg.online.site_conditions)
    schedule = load_expert_schedule(timeline)
    norm_stats = fit_norm_stats(cfg, lookups)
    run_paths.norm_stats_json.write_text(json.dumps(norm_stats.to_dict(), indent=4))

    cfg = with_observation_dims(cfg)
    make_env = partial(SimBlancoEnv, cfg=cfg, constraints_cfg=ActionConstraints(), norm_stats=norm_stats,
                       fields=lookups.fields[["ra", "dec"]], expert_schedule=schedule, timeline=timeline,
                       telescope=DES.telescope)
    train_cfg = cfg.online.train
    buffer = ReplayBuffer(capacity=train_cfg.buffer_capacity, seed=cfg.train.seed)
    collector = None
    try:
        env = make_env()
        n_actions = env.nfields * env.nfilters
        cfg = resolve_and_save(
            cfg=cfg,
            dataset_dims=dict(state_dim=cfg.data.state_dim, candidate_state_dim=cfg.data.candidate_state_dim,
                              num_candidates=env.nfields, num_filters=env.nfilters, num_actions=n_actions),
            dataset_feature_names={}, lr_scheduler_kwargs={},
            night_split=night_split(sorted(schedule["night"].unique()), cfg), outdir=run_paths.configs)
        del env
        algorithm = build_algorithm(cfg, device=device)
        algorithm.use_amp = False
        collector = RolloutCollector(env_fns=[make_env] * train_cfg.num_workers, policy=algorithm.policy,
                                     buffer=buffer, seed=cfg.train.seed, device=device)
        trainer = OnlineTrainer(algorithm=algorithm, collector=collector, run_paths=run_paths,
                                train_cfg=train_cfg, batch_size=cfg.train.batch_size, norm_stats=norm_stats.to_dict())
        start = time.time()
        trainer.fit()
        logger.info(f"Trained {train_cfg.total_env_steps} policy steps in {time.time() - start:.1f} s; "
                    f"results in {run_paths.root}")
    finally:
        if collector is not None:
            collector.close()


if __name__ == "__main__":
    main()
